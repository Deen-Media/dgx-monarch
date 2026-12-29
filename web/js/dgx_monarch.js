// Show driver fault and notice events as ComfyUI websocket toasts.
// See DESIGN.md sections 5.1 and 5.8 for the event contracts.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "dgx_monarch.faults",
    setup() {
        api.addEventListener("dgx-monarch.fault", (event) => {
            const message =
                (event.detail && event.detail.message) || String(event.detail || "unknown fault");
            const toast = app.extensionManager?.toast;
            if (toast && typeof toast.add === "function") {
                toast.add({
                    severity: "error",
                    summary: "DGX Monarch cluster fault",
                    detail: message,
                    life: 10000,
                });
            } else {
                console.error("[dgx-monarch] cluster fault:", message);
            }
        });

        // ComfyUI's toast manager gives a notice an id only through these, and
        // dismiss(id) is its one way to take a single notice down again.
        const shows = { error: "error", info: "info", success: "success", warn: "warning" };
        let openNotice = null;
        api.addEventListener("dgx-monarch.notice", (event) => {
            const detail = event.detail || {};
            const message = detail.message || "";
            // Phases that opt out (the gate's 2 to 4 proof renders and its
            // cross-residency check) still reach the sidebar event tail,
            // `dgxm top` and the log; only the toast is skipped, so the gate
            // does not stack toasts on the canvas.
            if (!message || detail.toast === false) return;
            const toast = app.extensionManager?.toast;
            const show = shows[detail.severity] || "info";
            if (typeof toast?.[show] !== "function") {
                console.info("[dgx-monarch]", message);
                return;
            }
            // A sticky notice (the identity gate runs for minutes) stays on
            // screen until the next shown notice replaces it.
            if (openNotice !== null) toast.dismiss(openNotice);
            // Not every notice is about the first render (queue-time graph
            // advice sends its own title); a payload with no summary, from an
            // older driver, gets the first-render title.
            const sticky = detail.sticky === true;
            const id = toast[show](detail.summary || "DGX Monarch: first render",
                { description: message, duration: sticky ? undefined : 15000 });
            openNotice = sticky ? id : null;
        });
    },
});
