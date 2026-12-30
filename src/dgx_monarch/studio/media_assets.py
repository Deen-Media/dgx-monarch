"""Validated input images and bounded, on-demand gallery thumbnails."""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import io
import json
import struct
from collections import OrderedDict
from typing import Any, cast

import aiohttp
from PIL import ExifTags, Image, ImageChops, UnidentifiedImageError

from .comfy import ComfyClient, safe_descriptor, transport_failure
from .contracts import StudioError, identifier, timestamp
from .store import Store

# The codes transport_failure gives a driver exchange that failed in transport.
TRANSPORT_CODES = frozenset({"driver_not_running", "driver_unknown"})


def _copy_failed() -> StudioError:
    """A copy that could not read the output: a failure the user can act on, with its own code."""
    return StudioError("asset_copy", "The output could not be read from the driver, so no copy was made. "
                       "Check the driver connection and use Send to edit again.", 503)

UPLOAD_BYTES = 2 * 1024 * 1024
# The one decoded-size rule for uploads and thumbnails: Studio decodes at most
# IMAGE_PIXELS (16 megapixels, 4096 x 4096) per image, checked from the header
# before any pixel is decoded.
IMAGE_PIXELS = 16 * 1024 * 1024
# A backstop only: four bytes per RGBA pixel at the pixel limit, plus 1 MiB for
# PNG filter bytes, compression framing and embedded metadata. No 8-bit image
# within the pixel rule reaches it, so the pixel rule is what binds.
SOURCE_BYTES = IMAGE_PIXELS * 4 + 1024 * 1024
CACHE_BYTES = 32 * 1024 * 1024
_DOWNSCALE = "Downscale the image to at most 16 megapixels (4096 x 4096 pixels) and try again."
# How each EXIF orientation other than 1 turns the stored pixels upright.
_UPRIGHT = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
            5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90}


def _upright(image: Image.Image) -> Image.Image:
    """The image turned as its EXIF orientation says, without its EXIF block.

    A block that cannot be read names no orientation, and the pixels are as good without it.
    ImageOps.exif_transpose would also write the other tags back, which fails on some that read
    well; Studio stores no EXIF, so it reads the one tag.
    """
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation)
    except (SyntaxError, ValueError, TypeError, struct.error):
        # Pillow also reads EXIF from a PNG's text: broken hex is a ValueError, plain text a TypeError.
        orientation = None
    image.info.pop("exif", None)
    method = _UPRIGHT.get(orientation) if isinstance(orientation, int) else None
    return image if method is None else image.transpose(method)


def _eight_bit(image: Image.Image) -> Image.Image:
    """A 16-bit grey image at 8 bits a sample, each rounded to the nearest; any other image as it is.

    A transparent shade is found among the 16-bit samples, since up to 257 of them share one at 8 bits.
    Pillow's own conversion clips, so every sample above 255 of 65535 would turn white. Pillow opens
    such a PNG as I;16, and older versions as I.
    """
    if image.mode not in {"I", "I;16"}:
        return image
    grey = image.point(lambda sample: sample * (1 / 257) + 0.5).convert("L")
    if isinstance(key := grey.info.pop("transparency", None), int):
        grey.putalpha(image.convert("I").point([0 if sample == key else 255 for sample in range(65536)], "L"))
    return grey


def _marked(data: bytes, image: Image.Image, stored: str) -> Image.Image:
    """A PNG's image with its transparent mark found among the samples as the file stores them.

    ``stored`` is Pillow's name for those samples. It brings them to 8 bits and keeps the mark as the
    file writes it: of 0 to 3 or 0 to 15 for a grey image of 2 or 4 bits, and of 16 bits for a colour.
    Of 1 bit it keeps 0 or 1 before version 12.2, and 0 or 255 since.
    """
    key = image.info.get("transparency")
    top = {"1": 1, "L;2": 3, "L;4": 15}.get(stored)
    if top is not None and isinstance(key, int):
        image.info["transparency"] = (key & top) * (255 // top)
    elif stored == "RGB;16B" and isinstance(key, tuple):
        # Pillow kept the high byte of each sample; read in the other byte order, the data gives the low one.
        low = Image.open(io.BytesIO(data))
        cast(Any, low).tile = [(*tile[:3], "RGB;16L") for tile in low.tile]
        alpha = Image.new("L", image.size)
        for plane, byte in zip((*image.split(), *low.split()), (*(sample >> 8 for sample in key), *(sample & 255 for sample in key)),
                               strict=True):
            alpha = ImageChops.lighter(alpha, plane.point([0 if value == byte else 255 for value in range(256)]))
        del image.info["transparency"]
        image.putalpha(alpha)
    return image


def _image(data: bytes) -> Image.Image:
    try:
        source = Image.open(io.BytesIO(data))
        if source.format not in {"PNG", "JPEG", "WEBP"}:
            raise StudioError("image_limit", "Use a PNG, JPEG or WebP image.", 413)
        pixels = source.width * source.height
        if pixels > IMAGE_PIXELS:
            raise StudioError("image_limit", _DOWNSCALE, 413)
        pillow_limit = Image.MAX_IMAGE_PIXELS
        if isinstance(pillow_limit, int) and pixels > pillow_limit:
            raise StudioError("invalid_image", "The input is not a complete supported image.")
        stored = str(source.tile[0][3]) if source.format == "PNG" and source.tile else ""
        source.load()
        return _eight_bit(_upright(_marked(data, source, stored))).convert("RGBA")
    except StudioError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        # Pillow raises SyntaxError for a PNG whose chunks break off between its pixel data.
        raise StudioError("invalid_image", "The input is not a complete supported image.") from exc


def prepare_upload(body: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    if not isinstance(body.get("kind"), str) or body["kind"] not in {"input", "mask"}:
        raise StudioError("asset_kind", "Choose an input image or mask.")
    if not isinstance(body.get("media_type"), str) or body["media_type"] not in {"image/png", "image/jpeg", "image/webp"}:
        raise StudioError("asset_type", "Use PNG, JPEG or WebP input.")
    encoded = body.get("data_base64")
    if not isinstance(encoded, str) or len(encoded) > ((UPLOAD_BYTES + 2) // 3) * 4:
        raise StudioError("asset_limit", "Input images must be at most 2 MiB.", 413)
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise StudioError("asset_encoding", "Input image encoding is invalid.") from exc
    if len(raw) > UPLOAD_BYTES:
        raise StudioError("asset_limit", "Input images must be at most 2 MiB.", 413)
    return normalized(raw)


def normalized(raw: bytes) -> tuple[bytes, dict[str, Any]]:
    """The stored form of an input image: an orientation-normalized RGBA PNG and its metadata."""
    image = _image(raw)
    output = io.BytesIO()
    # RGBA keeps mask alpha; the pixel rule, not the encoded size, bounds the result.
    image.save(output, format="PNG")
    payload = output.getvalue()
    if len(payload) > SOURCE_BYTES:
        raise StudioError("asset_limit", "The normalized image exceeds the 65 MiB backstop. " + _DOWNSCALE, 413)
    return payload, {"width": image.width, "height": image.height, "media_type": "image/png",
                     "orientation": "normalized", "sha256": hashlib.sha256(payload).hexdigest()}


def thumbnail(data: bytes) -> bytes:
    image = _image(data)
    image.thumbnail((320, 320))
    background = Image.new("RGB", image.size, "#111318")
    background.paste(image, mask=image.getchannel("A"))
    result = io.BytesIO()
    background.save(result, "JPEG", quality=78)
    return result.getvalue()


class MediaAssets:
    def __init__(self, store: Store, client: ComfyClient):
        self.store, self.client = store, client
        self.cache: OrderedDict[str, bytes] = OrderedDict()
        self.cache_bytes = 0
        self.semaphore = asyncio.Semaphore(2)
        # Send to edit's copies still running, by the output they copy.
        self.copying: dict[str, asyncio.Future[dict[str, Any]]] = {}

    async def upload(self, body: dict[str, Any]) -> dict[str, Any]:
        if "artifact_id" in body:
            return await self.copy_output(body)
        async with self.semaphore:
            data, metadata = await asyncio.to_thread(prepare_upload, body)
            return await self._store(data, metadata, body["kind"])

    async def copy_output(self, body: dict[str, Any]) -> dict[str, Any]:
        """Store a saved image output of a job as an input image, as Send to edit binds it.

        The bytes go from the driver to the driver's input store without crossing
        the browser, so the 2 MiB upload limit does not apply; the pixel rule and
        the 65 MiB backstop do. The copy is an upload record of its own, so a
        job output never widens a choice list.

        One copy per output: a press while that output's copy runs waits for the
        same copy, and a later press returns the copy already stored once the
        driver answers that it still serves that file. The browser stops waiting
        for a companion request after 20 seconds and the companion finishes the
        copy anyway, so the next press binds that copy instead of making another.
        When the driver answers that a stored copy's file is gone, the output is
        copied again into the same record, so no binding names the missing file;
        any other answer than that or the file binds nothing.
        """
        identity = body.get("artifact_id")
        if body.get("kind") != "input" or not isinstance(identity, str):
            raise StudioError("asset_source", "Send to edit copies one output as an input image.")
        source = self.store.get("artifacts", identity)
        if source.get("job_id") is None or source.get("kind") != "image" or source.get("source") == "live_preview":
            raise StudioError("asset_source", "Only a saved image output of a job can become an input image.")
        running = self.copying.get(identity)
        if running is None:
            running = self.copying[identity] = asyncio.ensure_future(self._live_copy(identity, source))

            def finished(done: asyncio.Future[dict[str, Any]]) -> None:
                self.copying.pop(identity, None)
                if not done.cancelled():
                    done.exception()  # read here, so a failure no press waited for logs nothing

            running.add_done_callback(finished)
        # A press the browser gave up on leaves its copy running for the next press.
        return await asyncio.shield(running)

    async def stop(self) -> None:
        """Cancel the copies still running and wait for them, before the driver session closes.

        A copy outlives the request that started it, so without this one could resume after
        the session closed and end in an error the request it served would log.
        """
        running = list(self.copying.values())
        for copy in running:
            copy.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    async def _live_copy(self, identity: str, source: dict[str, Any]) -> dict[str, Any]:
        """The stored copy if the driver still serves its file, else a new copy in its record."""
        stored = self.store.upload_copy(identity)
        if stored is not None and await self._driver_serves(stored):
            return stored
        return await self._copy(identity, source, replace=stored["id"] if stored else None)

    async def _driver_serves(self, record: dict[str, Any]) -> bool:
        """Whether the driver still serves a stored copy's file; one request, its body unread.

        ComfyUI's /view answers 200 for a file it holds and 404 for one it does not. Only
        a 404 says the file is gone; any other answer, like no answer, says the driver
        could not be asked, and the press binds nothing.
        """
        if self.client.session is None:
            raise StudioError("driver_offline", "Driver is unavailable.", 503)
        try:
            async with self.client.session.get(self.client.url("/view"), params=safe_descriptor(record),
                                               allow_redirects=False) as response:
                status = response.status
        except (aiohttp.ClientError, TimeoutError, OSError):
            status = None
        if status in (200, 404):
            return status == 200
        raise StudioError(
            "asset_copy",
            "The driver could not be asked whether it still holds this output's copy, so none was "
            "used. Check the driver connection and use Send to edit again.", 503)

    async def _copy(self, identity: str, source: dict[str, Any], replace: str | None = None) -> dict[str, Any]:
        async with self.semaphore:
            # A dropped driver connection, a read that stops or the driver's own timeout is a copy
            # failure the user can act on, not an internal error; the limits keep their own codes.
            try:
                response = await self.client.media(source)
                try:
                    if response.content_length and response.content_length > SOURCE_BYTES:
                        raise StudioError("asset_limit", "The output exceeds the 65 MiB backstop. " + _DOWNSCALE, 413)
                    raw = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        raw.extend(chunk)
                        if len(raw) > SOURCE_BYTES:
                            raise StudioError("asset_limit", "The output exceeds the 65 MiB backstop. " + _DOWNSCALE, 413)
                finally:
                    response.release()
            except StudioError as exc:
                if exc.code not in TRANSPORT_CODES:
                    raise
                raise _copy_failed() from exc
            except (aiohttp.ClientError, TimeoutError, OSError) as exc:
                raise _copy_failed() from exc
            data, metadata = await asyncio.to_thread(normalized, bytes(raw))
            return await self._store(data, metadata, "input", replace=replace, source_artifact_id=identity)

    async def _store(self, data: bytes, metadata: dict[str, Any], kind: str, *, replace: str | None = None,
                     **extra: Any) -> dict[str, Any]:
        """Upload a normalized PNG to the driver's input store and record it as an upload.

        ``replace`` names a record whose file the driver no longer serves; the new
        file takes its place in that record, under the same identity.
        """
        if self.client.session is None:
            raise StudioError("driver_offline", "Connect the driver before uploading inputs.", 503)
        name = identifier() + ".png"
        form = aiohttp.FormData()
        form.add_field("image", data, filename=name, content_type="image/png")
        form.add_field("type", "input")
        form.add_field("subfolder", "studio")
        form.add_field("overwrite", "false")
        try:
            async with self.client.session.post(self.client.url("/upload/image"), data=form,
                                                allow_redirects=False) as response:
                raw = bytearray()
                async for chunk in response.content.iter_chunked(8192):
                    raw.extend(chunk)
                    if len(raw) > 65536:
                        raise StudioError("asset_upload", "Driver upload reply exceeded the response budget.", 502)
                if response.status != 200:
                    raise StudioError("asset_upload", "Driver did not accept the input image.", 502)
                result = json.loads(raw)
                if not isinstance(result, dict):
                    raise StudioError("asset_upload", "Driver returned an invalid input identity.", 502)
                descriptor = safe_descriptor({**result, "filename": result.get("name")})
                if descriptor["type"] != "input":
                    raise StudioError("asset_upload", "Driver did not return an input asset.", 502)
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            if isinstance(exc, StudioError):
                raise
            raise StudioError("asset_upload_unknown", "Upload was interrupted; no job was submitted.", 503) from exc
        binding = "/".join(filter(None, (descriptor["subfolder"], descriptor["filename"])))
        if replace is not None:
            return self.store.update("artifacts", replace, {**descriptor, **metadata, **extra, "metadata": metadata,
                                                            "binding_value": binding})
        return self.store.create("artifacts", {"id": identifier(), **descriptor, **metadata, **extra,
                                 "metadata": metadata, "kind": kind, "job_id": None,
                                 "binding_value": binding, "created_at": timestamp()})

    async def preview(self, artifact_id: str) -> bytes:
        if artifact_id in self.cache:
            self.cache.move_to_end(artifact_id)
            return self.cache[artifact_id]
        async with self.semaphore:
            descriptor = self.store.get("artifacts", artifact_id)
            if descriptor.get("source") == "live_preview":
                from .live_preview import preview_frame
                return preview_frame(self.store, artifact_id)[0]
            response = await self.client.media(descriptor)
            try:
                if response.content_length and response.content_length > SOURCE_BYTES:
                    raise StudioError("thumbnail_limit", "Source exceeds the 65 MiB thumbnail backstop.", 413)
                raw = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    raw.extend(chunk)
                    if len(raw) > SOURCE_BYTES:
                        raise StudioError("thumbnail_limit", "Source exceeds the 65 MiB thumbnail backstop.", 413)
            except (aiohttp.ClientError, TimeoutError) as exc:
                # The driver went away or stalled mid-read: a driver state (503), not an internal error.
                raise transport_failure(exc) from exc
            finally:
                response.release()
            result = await asyncio.to_thread(thumbnail, bytes(raw))
            previous = self.cache.pop(artifact_id, None)
            self.cache_bytes -= len(previous) if previous else 0
            self.cache[artifact_id] = result
            self.cache_bytes += len(result)
            while self.cache_bytes > CACHE_BYTES:
                _, evicted = self.cache.popitem(last=False)
                self.cache_bytes -= len(evicted)
            return result
