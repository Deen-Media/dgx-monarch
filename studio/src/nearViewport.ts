/** The margin around the visible area within which a preview starts to download. */
export const NEAR_MARGIN = '200px';
/**
 * Studio's views scroll inside elements of the page, some inside another, and `rootMargin` widens
 * only the window: a preview below the edge of such an element would wait until it is in view.
 * `scrollMargin` widens every scrolling element from the preview up to the window, and the window
 * itself, so both together would count the margin twice. TypeScript 5.9 does not know it yet. A
 * browser without it starts each preview when it comes into view.
 */
const OPTIONS: IntersectionObserverInit & { scrollMargin: string } = { scrollMargin: NEAR_MARGIN };

/**
 * Call `onNear` once, when `element` comes within NEAR_MARGIN of the visible area, and return a
 * function that stops watching. Without an IntersectionObserver (an old browser, or a test
 * runtime) it calls `onNear` at once, as the thumbnails did before this gate.
 */
export function whenNearViewport(
  element: Element,
  onNear: () => void,
  Observer: typeof IntersectionObserver | undefined = globalThis.IntersectionObserver,
): () => void {
  if (Observer === undefined) {
    onNear();
    return () => {};
  }
  let done = false;
  const observer = new Observer((entries) => {
    if (done || !entries.some((entry) => entry.isIntersecting)) return;
    done = true;
    observer.disconnect();
    onNear();
  }, OPTIONS);
  observer.observe(element);
  return () => {
    done = true;
    observer.disconnect();
  };
}
