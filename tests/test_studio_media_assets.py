"""Image inputs are decoded, sanitized and bounded before crossing to ComfyUI."""
import asyncio
import base64
import hashlib
import io
import struct

import pytest
from PIL import Image, PngImagePlugin

from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.media_assets import SOURCE_BYTES, UPLOAD_BYTES, MediaAssets, prepare_upload, thumbnail


def image_body(mode="RGBA", size=(600, 400)):
    image = Image.new(mode, size)
    data = io.BytesIO()
    image.save(data, "PNG")
    return {"kind": "mask", "media_type": "image/png", "data_base64": base64.b64encode(data.getvalue()).decode()}


def detailed_jpeg(size=(1800, 1800)):
    """A small JPEG whose decoded pixels do not compress: its RGBA PNG passes 8 MiB."""
    image = Image.frombytes("RGB", size, hashlib.shake_256(b"studio").digest(size[0] * size[1] * 3))
    data = io.BytesIO()
    image.save(data, "JPEG", quality=35)
    return data.getvalue()


def test_mask_alpha_and_dimensions_survive_normalization_and_thumbnail_is_bounded():
    data, metadata = prepare_upload(image_body())
    with Image.open(io.BytesIO(data)) as result:
        assert result.size == (600, 400)
        assert result.getpixel((0, 0))[3] == 0
    assert metadata["orientation"] == "normalized"
    with Image.open(io.BytesIO(thumbnail(data))) as result:
        assert result.size == (320, 213)
        assert result.mode == "RGB"


def upload(data, media_type="image/png"):
    return prepare_upload({"kind": "input", "media_type": media_type, "data_base64": base64.b64encode(data).decode()})


def encoded(image, format_name="PNG", **options):
    data = io.BytesIO()
    image.save(data, format_name, **options)
    return data.getvalue()


SAMPLES = (0, 128, 129, 256, 20000, 32767, 32768, 65535)
AT_EIGHT_BITS = (0, 0, 1, 1, 78, 127, 128, 255)


def grey16():
    image = Image.new("I;16", (len(SAMPLES), 1))
    for column, sample in enumerate(SAMPLES):
        image.putpixel((column, 0), sample)
    return image


def test_a_16_bit_grey_image_keeps_its_shades():
    data, metadata = upload(encoded(grey16()))
    assert (metadata["width"], metadata["height"]) == (len(SAMPLES), 1)
    with Image.open(io.BytesIO(data)) as result:
        assert result.mode == "RGBA"
        assert [result.getpixel((column, 0)) for column in range(len(SAMPLES))] == [
            (grey, grey, grey, 255) for grey in AT_EIGHT_BITS]


def test_a_16_bit_grey_image_keeps_its_transparent_shade():
    data, _ = upload(encoded(grey16(), transparency=20000))
    with Image.open(io.BytesIO(data)) as result:
        assert [result.getpixel((column, 0))[3] for column in range(len(SAMPLES))] == [
            0 if sample == 20000 else 255 for sample in SAMPLES]


@pytest.mark.parametrize("mode", ["I", "I;16"])
def test_each_name_pillow_gives_a_16_bit_grey_image_is_scaled(mode):
    from dgx_monarch.studio.media_assets import _eight_bit
    image = Image.new(mode, (2, 1))
    image.putpixel((0, 0), 20000)
    image.putpixel((1, 0), 65535)
    scaled = _eight_bit(image)
    assert scaled.mode == "L" and [scaled.getpixel((column, 0)) for column in (0, 1)] == [78, 255]


def corner_image():
    """Red in the top left corner, blue elsewhere, wider than it is high."""
    image = Image.new("RGB", (3, 2), "#0000ff")
    image.putpixel((0, 0), (255, 0, 0))
    return image


@pytest.mark.parametrize("exif", [b"Exif\0\0garbage", b"MM\0*", b""], ids=["no-header", "cut-short", "none"])
@pytest.mark.parametrize("format_name", ["PNG", "WEBP"])
def test_an_unreadable_exif_block_leaves_the_picture_as_it_is(format_name, exif):
    options = {"lossless": True} if format_name == "WEBP" else {}
    source = encoded(corner_image(), format_name, **options, **({"exif": exif} if exif else {}))
    data, metadata = upload(source, "image/" + format_name.lower())
    assert (metadata["width"], metadata["height"]) == (3, 2)
    with Image.open(io.BytesIO(data)) as result:
        assert "exif" not in result.info
        assert [result.getpixel(spot)[:3] for spot in ((0, 0), (2, 1))] == [(255, 0, 0), (0, 0, 255)]
    with Image.open(io.BytesIO(thumbnail(source))) as result:
        assert result.size == (3, 2)


@pytest.mark.parametrize(("key", "text"), [
    ("Raw profile type exif", "\nexif\n       4\nnot hex\n"), ("exif", "plain text"),
], ids=["broken-hex", "plain-text"])
def test_unreadable_exif_in_a_png_text_chunk_leaves_the_picture_as_it_is(key, text):
    """ImageMagick keeps EXIF as hex in a text chunk, and Pillow reads it there."""
    chunks = PngImagePlugin.PngInfo()
    chunks.add_text(key, text, zip=True)
    source = encoded(corner_image(), pnginfo=chunks)
    data, metadata = upload(source)
    assert (metadata["width"], metadata["height"]) == (3, 2)
    with Image.open(io.BytesIO(data)) as result:
        assert result.getpixel((0, 0))[:3] == (255, 0, 0)
    with Image.open(io.BytesIO(thumbnail(source))) as result:
        assert result.size == (3, 2)


@pytest.mark.parametrize(("orientation", "size", "red"), [
    (1, (3, 2), (0, 0)), (2, (3, 2), (2, 0)), (3, (3, 2), (2, 1)), (4, (3, 2), (0, 1)),
    (5, (2, 3), (0, 0)), (6, (2, 3), (1, 0)), (7, (2, 3), (1, 2)), (8, (2, 3), (0, 2)),
])
def test_each_exif_orientation_is_applied_once(orientation, size, red):
    exif = Image.Exif()
    exif[0x0112] = orientation
    data, metadata = upload(encoded(corner_image(), exif=exif))
    assert (metadata["width"], metadata["height"]) == size
    with Image.open(io.BytesIO(data)) as result:
        assert "exif" not in result.info
        spots = [(x, y) for x in range(size[0]) for y in range(size[1]) if result.getpixel((x, y))[0] == 255]
        assert spots == [red]


def test_an_orientation_beside_a_tag_that_cannot_be_written_back_is_still_applied():
    """The block holds orientation 6 and a negative image length, which Pillow reads but cannot encode."""
    block = b"MM\0*" + struct.pack(">LH", 8, 2) + struct.pack(">HHLHH", 0x0112, 3, 1, 6, 0)
    block += struct.pack(">HHLl", 0x0101, 9, 1, -1) + struct.pack(">L", 0)
    _, metadata = upload(encoded(corner_image(), exif=block))
    assert (metadata["width"], metadata["height"]) == (2, 3)


def test_a_png_that_breaks_off_between_its_pixel_chunks_is_refused():
    image = Image.frombytes("RGB", (256, 256), hashlib.shake_256(b"chunks").digest(256 * 256 * 3))
    data = encoded(image)
    second = data.index(b"IDAT", data.index(b"IDAT") + 4)
    with pytest.raises(StudioError) as error:
        upload(data[:second] + b"I\0AT" + data[second + 4:])
    assert (error.value.code, error.value.status) == ("invalid_image", 400)


@pytest.mark.parametrize(("updates", "code", "status"), [
    ({"kind": []}, "asset_kind", 400), ({"media_type": []}, "asset_type", 400),
    ({"data_base64": "!invalid"}, "asset_encoding", 400),
    ({"data_base64": base64.b64encode(b"<svg onload='alert(1)'/>").decode()}, "invalid_image", 400),
    ({"data_base64": "a" * (3 * 1024 * 1024)}, "asset_limit", 413),
    # Each bound alone: the encoded length refuses before decoding, and the decoded
    # length refuses the one byte past 2 MiB that the encoded length admits.
    ({"data_base64": "!" * (3 * 1024 * 1024)}, "asset_limit", 413),
    ({"data_base64": base64.b64encode(bytes(UPLOAD_BYTES + 1)).decode()}, "asset_limit", 413),
])
def test_untrusted_or_oversized_uploads_refuse(updates, code, status):
    with pytest.raises(StudioError) as error:
        prepare_upload({**image_body(), **updates})
    assert (error.value.code, error.value.status) == (code, status)


def test_pixel_budget_precedes_decode_and_says_to_downscale(monkeypatch):
    from dgx_monarch.studio import media_assets
    monkeypatch.setattr(media_assets, "IMAGE_PIXELS", 10)
    with pytest.raises(StudioError) as error:
        prepare_upload(image_body())
    assert (error.value.code, error.value.status) == ("image_limit", 413)
    assert "Downscale the image to at most 16 megapixels" in str(error.value)


def test_detailed_input_within_the_stated_limits_is_not_refused_for_its_png_size():
    raw = detailed_jpeg()
    assert len(raw) <= UPLOAD_BYTES
    data, metadata = prepare_upload({"kind": "input", "media_type": "image/jpeg",
                                     "data_base64": base64.b64encode(raw).decode()})
    assert len(data) > 8 * 1024 * 1024
    assert (metadata["width"], metadata["height"], metadata["media_type"]) == (1800, 1800, "image/png")
    with Image.open(io.BytesIO(data)) as result:
        assert result.mode == "RGBA"


def test_backstop_sits_above_every_png_within_the_pixel_rule():
    assert SOURCE_BYTES > 16 * 1024 * 1024 * 4


def test_normalized_size_backstop_refuses_and_says_to_downscale(monkeypatch):
    from dgx_monarch.studio import media_assets
    monkeypatch.setattr(media_assets, "SOURCE_BYTES", 64)
    with pytest.raises(StudioError) as error:
        prepare_upload(image_body())
    assert (error.value.code, error.value.status) == ("asset_limit", 413)
    assert "Downscale the image" in str(error.value)


class _Response:
    def __init__(self, data, length):
        self.data, self.content_length, self.released = data, length, False
        self.content = self

    async def iter_chunked(self, size):
        for start in range(0, len(self.data), size):
            yield self.data[start:start + size]

    def release(self):
        self.released = True


class _Client:
    def __init__(self, response):
        self.response = response

    async def media(self, descriptor):
        return self.response


class _Store:
    def get(self, kind, identity):
        return {"id": identity, "filename": "large.png", "subfolder": "", "type": "output"}


def _large_png():
    data = io.BytesIO()
    Image.open(io.BytesIO(detailed_jpeg())).save(data, "PNG")
    return data.getvalue()


@pytest.mark.parametrize("declared", [True, False])
def test_thumbnail_reads_sources_past_8_mib_within_the_pixel_rule(declared):
    data = _large_png()
    assert len(data) > 8 * 1024 * 1024
    response = _Response(data, len(data) if declared else None)
    result = asyncio.run(MediaAssets(_Store(), _Client(response)).preview("large"))
    with Image.open(io.BytesIO(result)) as image:
        assert image.size == (320, 320)
    assert response.released


@pytest.mark.parametrize("declared", [True, False])
def test_thumbnail_backstop_refuses_declared_and_streamed_sources(monkeypatch, declared):
    from dgx_monarch.studio import media_assets
    monkeypatch.setattr(media_assets, "SOURCE_BYTES", 1024)
    data = _large_png()
    response = _Response(data, len(data) if declared else None)
    with pytest.raises(StudioError) as error:
        asyncio.run(MediaAssets(_Store(), _Client(response)).preview("large"))
    assert (error.value.code, error.value.status) == ("thumbnail_limit", 413)
    assert response.released


def test_image_decode_leaves_global_warning_filters_untouched_and_checks_pixels_before_load(monkeypatch):
    """Concurrent decodes do not mutate warnings.filters, and oversized headers refuse before Image.load()."""
    import threading
    import warnings
    from concurrent.futures import ThreadPoolExecutor

    from PIL import UnidentifiedImageError

    from dgx_monarch.studio import media_assets

    baseline_filters = list(warnings.filters)
    barrier = threading.Barrier(2, timeout=5.0)
    seen_filters: list[list] = []

    class _FakeImg:
        def __init__(self, *, width: int, height: int, fail_load: bool = False):
            self.format, self.mode, self.info = "PNG", "RGB", {}
            self.width = width
            self.height = height
            self._fail_load = fail_load
            self.loaded = False

        def load(self):
            self.loaded = True
            seen_filters.append(list(warnings.filters))
            barrier.wait()
            if self._fail_load:
                raise UnidentifiedImageError("broken stream")

        def getexif(self):
            return {}

        def convert(self, _mode):
            return self

    def _fake_open(stream):
        payload = stream.getvalue()
        if payload == b"too-big":
            return _FakeImg(width=5000, height=5000)
        return _FakeImg(width=16, height=16, fail_load=(payload == b"bad"))

    monkeypatch.setattr(media_assets.Image, "open", _fake_open)

    # 1. Oversized image header refuses before source.load() runs.
    with pytest.raises(StudioError) as err:
        media_assets._image(b"too-big")
    assert (err.value.code, err.value.status) == ("image_limit", 413)
    assert list(warnings.filters) == baseline_filters

    # 2. Interleaved concurrent success + failure decodes never alter warnings.filters.
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok_future = pool.submit(media_assets._image, b"good")
        bad_future = pool.submit(media_assets._image, b"bad")
        ok_img = ok_future.result(timeout=5.0)
        assert ok_img.loaded is True
        with pytest.raises(StudioError) as bad_err:
            bad_future.result(timeout=5.0)
        assert bad_err.value.code == "invalid_image"

    assert len(seen_filters) == 2
    assert all(snap == baseline_filters for snap in seen_filters)
    assert list(warnings.filters) == baseline_filters
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.warn("unrelated warning", UserWarning, stacklevel=1)
    assert [str(item.message) for item in caught] == ["unrelated warning"]

    # Lower configured Pillow MAX_IMAGE_PIXELS is still enforced without mutating warnings.filters.
    monkeypatch.setattr(media_assets.Image, "MAX_IMAGE_PIXELS", 4)
    filters_before = list(warnings.filters)
    with pytest.raises(StudioError) as err:
        media_assets._image(b"good")
    assert err.value.code == "invalid_image"
    assert list(warnings.filters) == filters_before
