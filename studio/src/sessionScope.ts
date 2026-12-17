/**
 * What the page holds about one companion beyond the connection's own fields: the viewer's
 * chosen result, an upload receipt, drawn video posters. Each holder registers how to let go,
 * and Disconnect runs them all, so nothing of the session it ends names a record to the next.
 */
const holders = new Set<() => void>();

/** Register how to let go of session state; the function it gives back removes the holder. */
export function onLeave(release: () => void): () => void {
  holders.add(release);
  return () => holders.delete(release);
}

let session = 0;
/**
 * A mark of the session now held. A request takes it when it starts and compares it when its
 * answer arrives: an answer for a session that was let go meanwhile writes nothing.
 */
export const sessionMark = () => session;

/** Let go of everything held for the session; one holder that throws does not keep the rest. */
export function leaveSession() {
  session++;
  for (const release of [...holders]) {
    try {
      release();
    } catch {
      // The other holders still let go.
    }
  }
}
