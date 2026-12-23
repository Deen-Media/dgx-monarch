"""Python fragments that setup service scripts embed for the worker generation marker and their start record."""

from __future__ import annotations

from .lifecycle_generation import GENERATION_FORMAT, GENERATION_MARKER_REL


def generation_reader_source(token: str) -> str:
    """Return marker and lock helpers; the host program first defines ``home`` and ``acquire_generation_lock``."""
    return f"""generation=home/{GENERATION_MARKER_REL!r}; expected_generation={token!r}
generation_format={GENERATION_FORMAT!r}
def acquire_generation_fence(seconds=0):
 deadline=time.monotonic()+seconds
 while True:
  try: return acquire_generation_lock(home,True)
  except BlockingIOError:
   if time.monotonic()>=deadline: return None
  except (OSError,RuntimeError): return None
  time.sleep(.05)
def release_generation_fence(fd):
 if fd is None: return
 try: fcntl.flock(fd,fcntl.LOCK_UN)
 finally: os.close(fd)
def current_boot():
 try:
  value=(pathlib.Path('/proc')/'sys/kernel/random/boot_id').read_text(encoding='ascii')
  return value.strip() if value.endswith('\\n') and 1<len(value)<=65 else None
 except (OSError,UnicodeError): return None
def generation_identity():
 try:
  one=generation.lstat()
  if (not stat.S_ISREG(one.st_mode) or stat.S_ISLNK(one.st_mode) or one.st_uid!=os.geteuid()
      or one.st_mode&0o077 or not 1<=one.st_size<=256): return None
  value=generation.read_text(encoding='ascii'); two=generation.lstat(); lines=value.splitlines()
 except (OSError,UnicodeError): return None
 if ((one.st_dev,one.st_ino)!=(two.st_dev,two.st_ino) or not value.endswith('\\n') or len(lines)!=4
     or lines[0]!=generation_format or lines[1]!=expected_generation or lines[2]!=current_boot()): return None
 identity=lines[3].split(':',1)
 return tuple(identity) if len(identity)==2 and all(part.isdigit() for part in identity) else None
"""


def generation_recorder_source(token: str) -> str:
    """Return the reader helpers plus ``record_generation``, which renames a new V1 marker into place."""
    return generation_reader_source(token) + """
def record_generation(fencefd,pid='0',birth='0',invalidate=False):
 boot=current_boot()
 if fencefd is None or boot is None or not pid.isdigit() or not birth.isdigit(): return False
 temporary=generation.parent/f'.worker-generation-{expected_generation}-{os.getpid()}'
 if invalidate:
  try: generation.unlink()
  except FileNotFoundError: pass
  except OSError: return False
 created=False
 try:
  fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600); created=True
  with os.fdopen(fd,'w',encoding='ascii') as out:
   out.write(f'{generation_format}\\n{expected_generation}\\n{boot}\\n{pid}:{birth}\\n'); out.flush(); os.fsync(out.fileno())
  os.replace(temporary,generation)
  parent=os.open(generation.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0)|getattr(os,'O_NOFOLLOW',0))
  os.fsync(parent); os.close(parent)
 except OSError:
  if created:
   try: temporary.unlink()
   except OSError: pass
  return False
 return generation_identity()==(pid,birth)
"""


# Every start of the unit removes the marker, so a missing one has two meanings:
# this run's start was never proven, or it was, and somebody restarted the Worker
# since. The transaction folder's start.json tells them apart. It says "asked"
# from before systemd is asked to start the unit, and "proven" from before the
# marker is written. Setup can end between any two of these steps: a marker, and so
# a Worker somebody may have restarted since, never exists beside an "asked".
_START_RECORD = """
def start_record(state):
 return {'schema':1,'token':reservation.get('token'),'ordinal':reservation.get('ordinal'),
         'source_manifest':reservation.get('source_manifest'),'txn_dev':reservation.get('txn_dev'),
         'txn_ino':reservation.get('txn_ino'),'state':state}
"""


def start_writer_source() -> str:
    """Return ``record_start``; the host program first defines ``txn`` and its checked ``reservation``."""
    return _START_RECORD + """
def record_start(state):
 fd=os.open(txn/'start.tmp',os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
 with os.fdopen(fd,'w',encoding='ascii') as out:
  json.dump(start_record(state),out,sort_keys=True,separators=(',',':')); out.flush(); os.fsync(out.fileno())
 os.replace(txn/'start.tmp',txn/'start.json')
 parent=os.open(txn,os.O_RDONLY|getattr(os,'O_DIRECTORY',0)|getattr(os,'O_NOFOLLOW',0)); os.fsync(parent); os.close(parent)
"""


def start_reader_source() -> str:
    """Return ``start_unproven``, true only for this run's own record of a start that was never proven."""
    return _START_RECORD + """
def start_unproven():
 try: record,_=trusted_json(txn/'start.json')
 except (OSError,RuntimeError,ValueError): return False
 return record==start_record('asked')
"""
