import type { Draft } from './model';
import type { Layout, RecordData, RecordKind } from './contracts';

interface Workspace {
  draft: Draft;
  selectedArtifactId?: string;
  activeJobIds: string[];
  layout: Layout;
}

/** Why a new record of this kind cannot be saved from the workspace, or an empty text. */
export const missingContent = (kind: RecordKind, draft: Pick<Draft, 'workflow'>) =>
  kind === 'workflows' && !draft.workflow
    ? 'Load a workflow in Create first. The draft holds none to save.'
    : '';

/** The workflow a saved record holds. An older record can have been saved without one. */
export function savedWorkflow(data: RecordData) {
  if (!data.workflow)
    throw new Error(
      `${data.name ? `The record ${data.name}` : 'This record'} was saved without a workflow, so there is nothing to load. Remove it, or save the workflow again from Create.`,
    );
  return data.workflow;
}

/** Editing metadata preserves the captured content; only a new record captures the workspace. */
export function recordContent(
  kind: RecordKind,
  existing: RecordData | null,
  workspace: Workspace,
): RecordData {
  if (existing) return { ...existing };
  if (kind === 'presets') return { draft: workspace.draft };
  if (kind === 'sessions')
    return {
      draft: workspace.draft,
      selected_artifact_id: workspace.selectedArtifactId,
      active_job_ids: workspace.activeJobIds,
      layout: workspace.layout,
    };
  if (kind === 'workflows') return { workflow: workspace.draft.workflow ?? undefined };
  return {};
}
