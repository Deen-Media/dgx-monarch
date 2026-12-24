"""Guided setup's read-back program: is what the transaction published there, loaded and running?"""

from __future__ import annotations


def build_probe_script(pybin: str, header: str) -> str:
    """Return the standalone read-back script; ``header`` is the activation module's ``_header(lock=False)``."""
    return f"""{pybin}
"$PYBIN" -I -S -B - <<'PY'
{header}
deadline=time.monotonic()+20
def source_current():
 try:
  release=base/'releases'/f'{{reservation.get("token")}}-{{reservation.get("ordinal")}}'
  if data.get('managed_source'):
   source=release/'site'; package=source/'dgx_monarch'; ri=release.lstat()
   marker,_=trusted_json(release/'setup.json')
   location_ok=((ri.st_dev,ri.st_ino)==(slot_record.get('slot_dev'),slot_record.get('slot_ino'))
       and marker==slot_record)
  else:
   source=pathlib.Path(data.get('link_target','')); package=source/'dgx_monarch'
   archive=txn/'local-slot'; ai=archive.lstat(); marker,_=trusted_json(archive/'setup.json')
   archived_site=(archive/'site').lstat()
   location_ok=(not os.path.lexists(release)
       and (ai.st_dev,ai.st_ino)==(slot_record.get('slot_dev'),slot_record.get('slot_ino'))
       and (archived_site.st_dev,archived_site.st_ino)==(slot_record.get('site_dev'),slot_record.get('site_ino'))
       and marker==slot_record)
  si=source.lstat(); pi=package.lstat()
  site_ok=(stat.S_ISDIR(si.st_mode) and not stat.S_ISLNK(si.st_mode) and not unsafe(si,str(source)))
  if data.get('managed_source'):
   site_ok=site_ok and (si.st_dev,si.st_ino)==(slot_record.get('site_dev'),slot_record.get('site_ino'))
  return (location_ok and site_ok and stat.S_ISDIR(pi.st_mode) and not stat.S_ISLNK(pi.st_mode) and not unsafe(pi,str(package))
      and trusted_manifest(package)==data.get('source_manifest'))
 except (OSError,RuntimeError,ValueError): return False
while True:
 u=unit_state(); live=live_state(); e=enable_state(); fields=manager(); load=loaded(fields); on=enabled()
 active=None if fields is None else fields.get('ActiveState')=='active' if fields.get('ActiveState') in ('active','inactive') else None
 worker,actors,any_worker,pid=processes(fields); listening=listener(pid if data.get('start') else 0)
 born=birth(pid) if data.get('start') else 'idle'
 expected_identity=(str(pid),born) if data.get('start') and born is not None else ('0','0') if not data.get('start') else None
 authority=expected_identity is not None and generation_identity()==expected_identity
 run_ok=(worker is True and actors is False and listening is True) if data.get('start') else (any_worker is False and actors is False and listening is False)
 enable_ok=(e=='owned' and on is True) if data.get('start') else (e=='absent' and on is False)
 if (authority is True and source_current() and u=='owned' and live=='owned' and load=='owned'
     and active is data.get('start') and enable_ok and run_ok):
  again=manager(); same=(again is not None and fields is not None and again.get('MainPID')==fields.get('MainPID')
        and again.get('ActiveState')==fields.get('ActiveState') and loaded(again)=='owned'
        and unit_state()=='owned' and live_state()=='owned' and enable_state()==e
        and generation_identity()==expected_identity)
  worker2,actors2,any_worker2,pid2=processes(again)
  stable_run=(pid2==pid and worker2 is True and actors2 is False and any_worker2 is True
              and listener(pid2) is True and born is not None and birth(pid2)==born) if data.get('start') else (
              any_worker2 is False and actors2 is False and listener() is False)
  if same and stable_run and source_current(): print('NEW'); break
 if (authority is not True or not data.get('start') or time.monotonic()>=deadline or u!='owned'
     or live!='owned' or e!='owned' or load!='owned' or on is not True or active is False):
  print('UNKNOWN'); break
 time.sleep(.25)
PY
"""
