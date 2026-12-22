import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { useAuth } from "../auth/AuthContext";
import { AppHeader } from "../components/AppHeader";
import { Dialog } from "../components/Dialog";
import { api, isAbortError } from "../lib/api";
import { errorMessage } from "../lib/format";
import type { Entity, EntityKind } from "../lib/types";

type ManagedKind = Extract<EntityKind, "speaker" | "ministry_group">;

const KIND_LABELS: Record<ManagedKind, { singular: string; plural: string }> = {
  speaker: { singular: "speaker", plural: "Speakers" },
  ministry_group: { singular: "ministry group", plural: "Ministry groups" },
};

type EntityDialog =
  | { type: "rename"; kind: ManagedKind; entity: Entity }
  | { type: "merge"; kind: ManagedKind; entity: Entity }
  | null;

export function EntitiesPage() {
  const { capabilities } = useAuth();
  const canEdit = capabilities?.edit_library === true;

  const [speakers, setSpeakers] = useState<Entity[] | null>(null);
  const [groups, setGroups] = useState<Entity[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [createKind, setCreateKind] = useState<ManagedKind>("speaker");
  const [newName, setNewName] = useState("");
  const [creating, setCreating] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [dialog, setDialog] = useState<EntityDialog>(null);
  const [dialogName, setDialogName] = useState("");
  const [mergeTarget, setMergeTarget] = useState("");
  const loadSeq = useRef(0);

  const load = useCallback(async (signal?: AbortSignal) => {
    const seq = ++loadSeq.current;
    setLoading(true);
    setLoadError(null);
    try {
      const [speakerResult, groupResult] = await Promise.all([
        api.listEntities("speaker", signal),
        api.listEntities("ministry_group", signal),
      ]);
      if (seq !== loadSeq.current || signal?.aborted) return;
      setSpeakers(speakerResult?.entities ?? []);
      setGroups(groupResult?.entities ?? []);
    } catch (caught) {
      if (seq !== loadSeq.current || signal?.aborted) return;
      if (isAbortError(caught)) return;
      setLoadError(errorMessage(caught));
    } finally {
      if (seq === loadSeq.current && !signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!canEdit) return;
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [canEdit, load]);

  if (!canEdit) {
    return (
      <>
        <AppHeader />
        <main id="main-content" className="page">
          <div className="empty-state access-denied">
            <h1 className="empty-title">Access restricted</h1>
            <p className="empty-copy">
              Master entities require library edit access. Ask a library maintainer or
              leader if you need to manage speakers or ministry groups.
            </p>
          </div>
        </main>
      </>
    );
  }

  const handleCreate = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (creating) return;
    setFormError(null);
    setNotice(null);
    setActionError(null);
    const cleaned = newName.trim();
    if (!cleaned) {
      setFormError("Enter a name.");
      return;
    }
    setCreating(true);
    try {
      await api.createEntity(createKind, cleaned);
      setNewName("");
      setNotice(`Created ${KIND_LABELS[createKind].singular} ${cleaned}.`);
      await load();
    } catch (caught) {
      setFormError(errorMessage(caught));
    } finally {
      setCreating(false);
    }
  };

  const openDialog = (next: Exclude<EntityDialog, null>, initialName = "") => {
    setActionError(null);
    setNotice(null);
    setDialogName(initialName);
    setMergeTarget("");
    setDialog(next);
  };

  const closeDialog = () => {
    if (pending) return;
    setDialog(null);
    setActionError(null);
  };

  const runMutation = async (
    key: string,
    action: () => Promise<unknown>,
    successMessage: string,
  ): Promise<void> => {
    if (pending) return;
    setPending(key);
    setActionError(null);
    setNotice(null);
    try {
      await action();
      setPending(null);
      setDialog(null);
      setNotice(successMessage);
      await load();
    } catch (caught) {
      setActionError(errorMessage(caught));
    } finally {
      setPending(null);
    }
  };

  const handleDialogSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!dialog || pending) return;
    if (dialog.type === "rename") {
      const cleaned = dialogName.trim();
      if (!cleaned) {
        setActionError("Enter a new name.");
        return;
      }
      await runMutation(
        `rename:${dialog.entity.id}`,
        () => api.renameEntity(dialog.entity.id, cleaned),
        `Renamed to “${cleaned}”.`,
      );
      return;
    }
    if (!mergeTarget) {
      setActionError("Choose the entity to merge into.");
      return;
    }
    const target =
      dialog.kind === "speaker"
        ? (speakers ?? []).find((entity) => entity.id === mergeTarget)
        : (groups ?? []).find((entity) => entity.id === mergeTarget);
    await runMutation(
      `merge:${dialog.entity.id}`,
      () => api.mergeEntities(dialog.entity.id, mergeTarget),
      `Merged “${dialog.entity.name}” into “${target?.name ?? mergeTarget}”.`,
    );
  };

  const dialogEntities =
    dialog?.type === "merge"
      ? (dialog.kind === "speaker" ? (speakers ?? []) : (groups ?? [])).filter(
          (entity) => entity.id !== dialog.entity.id,
        )
      : [];

  const renderSection = (kind: ManagedKind, list: Entity[] | null) => {
    const labels = KIND_LABELS[kind];
    return (
      <section
        key={kind}
        className="review-panel"
        aria-labelledby={`${kind}-heading`}
      >
        <div className="section-head">
          <div>
            <h2 className="section-title" id={`${kind}-heading`}>
              {labels.plural}
            </h2>
            <p className="section-sub">
              {list === null
                ? "Loading…"
                : list.length === 0
                  ? `No confirmed ${labels.plural.toLowerCase()} yet.`
                  : `${list.length} confirmed ${list.length === 1 ? labels.singular : labels.plural.toLowerCase()}`}
            </p>
          </div>
        </div>
        {list === null ? (
          <p className="loading-note" role="status">
            Loading {labels.plural.toLowerCase()}…
          </p>
        ) : list.length === 0 ? (
          <p className="none-text">Add the first {labels.singular} above.</p>
        ) : (
          <ul className="entity-list">
            {list.map((entity) => (
              <li key={entity.id} className="entity-row">
                <div className="entity-copy">
                  <strong className="entity-name">{entity.name}</strong>
                  <span className="entity-meta">
                    {labels.singular}
                    {entity.aliases.length > 0 ? ` · aliases: ${entity.aliases.join(", ")}` : ""}
                  </span>
                </div>
                <div className="entity-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    aria-label={`Rename ${entity.name}`}
                    onClick={() => openDialog({ type: "rename", kind, entity }, entity.name)}
                    disabled={pending !== null}
                  >
                    Rename
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    aria-label={`Merge ${entity.name}`}
                    onClick={() => openDialog({ type: "merge", kind, entity })}
                    disabled={pending !== null || list.length < 2}
                  >
                    Merge
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>
    );
  };

  return (
    <>
      <AppHeader />
      <main id="main-content" className="page">
        <div className="page-head">
          <div className="page-head-copy">
            <p className="page-kicker">Master mapping</p>
            <h1 className="page-title">Entities</h1>
            <p className="page-lede">
              Manage canonical speakers and ministry groups. Use exact names, including
              UTF-8 names, and merge duplicates without losing aliases. Events remain
              descriptive tags in the Library.
            </p>
          </div>
          <div className="page-head-actions">
            <button
              type="button"
              className="btn btn-quiet btn-sm"
              onClick={() => void load()}
              disabled={loading}
            >
              Refresh
            </button>
          </div>
        </div>

        <section className="admin-panel" aria-labelledby="create-entity-heading">
          <h2 className="section-title" id="create-entity-heading">
            Create entity
          </h2>
          <p className="panel-intro">
            Names are never generated automatically. Existing active duplicates return a
            conflict error.
          </p>
          <form className="entity-create-form" onSubmit={(event) => void handleCreate(event)} noValidate>
            <div className="form-field">
              <label className="field-label" htmlFor="entity-type">
                Entity type
              </label>
              <select
                id="entity-type"
                className="table-select"
                value={createKind}
                onChange={(event) => setCreateKind(event.target.value as ManagedKind)}
                disabled={creating}
              >
                <option value="speaker">Speaker</option>
                <option value="ministry_group">Ministry group</option>
              </select>
            </div>
            <div className="form-field">
              <label className="field-label" htmlFor="entity-new-name">
                New entity name
              </label>
              <input
                id="entity-new-name"
                className="text-input"
                type="text"
                value={newName}
                onChange={(event) => setNewName(event.target.value)}
                autoComplete="off"
                disabled={creating}
              />
            </div>
            <div className="form-field">
              <button type="submit" className="btn btn-primary" disabled={creating}>
                {creating ? "Creating…" : "Create entity"}
              </button>
            </div>
          </form>
          {formError ? (
            <p className="form-error" role="alert">
              {formError}
            </p>
          ) : null}
        </section>

        {loadError ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">Could not load entities</p>
              <p className="error-copy">{loadError}</p>
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => void load()}>
              Try again
            </button>
          </div>
        ) : null}

        {actionError && !dialog ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">The entity change could not be saved</p>
              <p className="error-copy">{actionError}</p>
            </div>
          </div>
        ) : null}

        {notice ? (
          <p className="form-success review-notice" role="status">
            {notice}
          </p>
        ) : null}

        {renderSection("speaker", speakers)}
        {renderSection("ministry_group", groups)}
      </main>

      {dialog ? (
        <Dialog
          titleId="entity-dialog-title"
          title={
            dialog.type === "rename"
              ? `Rename ${KIND_LABELS[dialog.kind].singular}`
              : `Merge ${KIND_LABELS[dialog.kind].singular}`
          }
          onClose={closeDialog}
        >
          <form className="dialog-form" onSubmit={(event) => void handleDialogSubmit(event)}>
            {dialog.type === "rename" ? (
              <>
                <p className="panel-intro">
                  Rename <strong>{dialog.entity.name}</strong>. The previous name stays as
                  an alias.
                </p>
                <div className="form-field">
                  <label className="field-label" htmlFor="entity-rename-name">
                    New name
                  </label>
                  <input
                    id="entity-rename-name"
                    className="text-input"
                    type="text"
                    value={dialogName}
                    onChange={(event) => setDialogName(event.target.value)}
                    autoComplete="off"
                    data-autofocus
                    disabled={pending !== null}
                  />
                </div>
              </>
            ) : (
              <>
                <p className="panel-intro">
                  Merge <strong>{dialog.entity.name}</strong> into another{" "}
                  {KIND_LABELS[dialog.kind].singular}. The source name becomes an alias
                  and tags move to the target. This can be undone from History.
                </p>
                <div className="form-field">
                  <label className="field-label" htmlFor="entity-merge-target">
                    Merge into
                  </label>
                  <select
                    id="entity-merge-target"
                    className="table-select"
                    value={mergeTarget}
                    onChange={(event) => setMergeTarget(event.target.value)}
                    data-autofocus
                    disabled={pending !== null}
                  >
                    <option value="">Select an entity…</option>
                    {dialogEntities.map((entity) => (
                      <option key={entity.id} value={entity.id}>
                        {entity.name}
                      </option>
                    ))}
                  </select>
                </div>
              </>
            )}

            {actionError ? (
              <p className="form-error" role="alert">
                {actionError}
              </p>
            ) : null}

            <div className="dialog-actions">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={closeDialog}
                disabled={pending !== null}
              >
                Cancel
              </button>
              <button type="submit" className="btn btn-primary" disabled={pending !== null}>
                {pending !== null
                  ? "Saving…"
                  : dialog.type === "rename"
                    ? "Save name"
                    : "Merge entities"}
              </button>
            </div>
          </form>
        </Dialog>
      ) : null}
    </>
  );
}
