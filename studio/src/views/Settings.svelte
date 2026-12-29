<script lang="ts">
  import type { Draft } from '../model';
  import { restoreDraft } from '../model';
  import { exportJSON } from '../files';
  import { readExactFile } from '../exactJson';
  import { checkImportFile, checkRequestBody, requestLimit } from '../api';
  import type { Capabilities, ReportError } from '../contracts';
  let {
    draft,
    width = $bindable(),
    showTelemetry = $bindable(),
    showConsole = $bindable(),
    capabilities,
    driverState,
    onimport,
    disconnect,
    fail,
  }: {
    draft: Draft;
    width: number;
    showTelemetry: boolean;
    showConsole: boolean;
    capabilities: Capabilities;
    driverState?: string;
    onimport: (draft: Draft) => Promise<void>;
    disconnect: () => void;
    fail: ReportError;
  } = $props();
  /** Export the current draft with exact integers, surfacing refusals through fail. */
  function exportDraft() {
    try {
      exportJSON(draft, 'monarch-draft.json');
    } catch (error) {
      fail(error);
    }
  }
  /** Load a draft file with every digit the export wrote; a number no browser can hold is refused by name. */
  async function importDraftFile(input: { files: ArrayLike<File> | null; value: string }) {
    try {
      const file = input.files?.[0];
      if (!file) return;
      const limit = requestLimit(capabilities);
      checkImportFile(file.size, limit, 'Draft file');
      const imported = restoreDraft(readExactFile(await file.text()));
      checkRequestBody({ workflow: imported.workflow }, limit, 'The draft workflow');
      await onimport(imported);
    } catch (error) {
      fail(error);
    } finally {
      input.value = '';
    }
  }
</script>

<section class="page-section">
  <div class="section-heading">
    <div>
      <span class="eyebrow">WORKSPACE PREFERENCES</span>
      <h1>Settings</h1>
    </div>
  </div>
  <div class="operation-grid">
    <div class="surface">
      <h2>Layout</h2>
      <label for="panel-width">Control panel width · {width}px</label><input
        id="panel-width"
        type="range"
        min="280"
        max="520"
        step="10"
        bind:value={width}
      />
      <p class="muted">
        Used in windows wider than 1250 px. A narrower window sets the panel's width itself.
      </p>
      <label class="check-line"
        ><input type="checkbox" bind:checked={showTelemetry} /> Spark telemetry panel</label
      ><label class="check-line"
        ><input type="checkbox" bind:checked={showConsole} /> Event console</label
      ><button onclick={exportDraft}>Export recoverable draft</button><label
        class="button import-label"
        >Import draft<input
          type="file"
          accept=".json"
          onchange={(e) => void importDraftFile(e.currentTarget)}
        /></label
      >
    </div>
    <div class="surface">
      <h2>Connection & retention</h2>
      <p>Host: {location.host}</p>
      <p>
        Schema: {capabilities.schema_version ?? 'unknown'} · Driver: {driverState ?? 'unknown'}
      </p>
      <p class="muted">
        Drafts and layout are local to this browser. Shared records live in the companion. Tokens
        are limited to tab session storage.
      </p>
      <p class="muted">
        Event console: 400 lines / 128 KiB. Gallery: 100 records per page, up to 2,000 per window.
        Viewer: selected media only, 64 MiB per file. Polling backs off to 30 seconds and pauses
        while hidden.
      </p>
      <button onclick={disconnect}>Disconnect and forget token</button>
      <details>
        <summary>Capability contract</summary>
        <pre>{JSON.stringify(capabilities, null, 2)}</pre>
      </details>
    </div>
  </div>
</section>
