import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { useAuth } from "../auth/AuthContext";
import { AppHeader } from "../components/AppHeader";
import { Dialog } from "../components/Dialog";
import { api, isAbortError } from "../lib/api";
import { errorMessage, formatDate, formatDuration } from "../lib/format";
import type { Entity, FaceCluster } from "../lib/types";

type PeopleDialog =
  | { type: "confirm"; cluster: FaceCluster }
  | { type: "rename"; entity: Entity }
  | { type: "merge"; entity: Entity }
  | null;

function clusterLabel(index: number): string {
  return `Unnamed face cluster ${index + 1}`;
}

export function PeoplePage() {
  const { capabilities } = useAuth();
  const canEdit = capabilities?.edit_library === true;

  const [clusters, setClusters] = useState<FaceCluster[] | null>(null);
  const [people, setPeople] = useState<Entity[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [dialog, setDialog] = useState<PeopleDialog>(null);
  const [nameInput, setNameInput] = useState("");
  const [mergeTarget, setMergeTarget] = useState("");
  const [assignChoice, setAssignChoice] = useState<Record<string, string>>({});
  const [splitSelection, setSplitSelection] = useState<Record<string, string[]>>({});
  const loadSeq = useRef(0);

  const load = useCallback(async (signal?: AbortSignal) => {
    const seq = ++loadSeq.current;
    setLoading(true);
    setLoadError(null);
    try {
      const [clusterResult, peopleResult] = await Promise.all([
        api.listFaceClusters("all", signal),
        api.listEntities("person", signal),
      ]);
      if (seq !== loadSeq.current || signal?.aborted) return;
      setClusters(clusterResult?.clusters ?? []);
      setPeople(peopleResult?.entities ?? []);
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

  const openDialog = (next: Exclude<PeopleDialog, null>, initialName = "") => {
    setActionError(null);
    setNotice(null);
    setNameInput(initialName);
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
    options: { closeDialog?: boolean } = {},
  ): Promise<boolean> => {
    if (pending) return false;
    setPending(key);
    setActionError(null);
    setNotice(null);
    try {
      await action();
      if (options.closeDialog) setDialog(null);
      setNotice(successMessage);
      await load();
      return true;
    } catch (caught) {
      setActionError(errorMessage(caught));
      return false;
    } finally {
      setPending(null);
    }
  };

  if (!canEdit) {
    return (
      <>
        <AppHeader />
        <main id="main-content" className="page">
          <div className="empty-state access-denied">
            <h1 className="empty-title">Access restricted</h1>
            <p className="empty-copy">
              People review requires library edit access. Ask a library maintainer or
              leader if you need to review face clusters.
            </p>
          </div>
        </main>
      </>
    );
  }

  const candidateClusters = (clusters ?? []).filter((cluster) => cluster.status === "candidate");
  const confirmedClusters = (clusters ?? []).filter((cluster) => cluster.status === "confirmed");
  const peopleList = people ?? [];

  const handleDialogSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!dialog || pending) return;
    if (dialog.type === "confirm") {
      const cleaned = nameInput.trim();
      if (!cleaned) {
        setActionError("Enter a person name to confirm this cluster.");
        return;
      }
      await runMutation(
        `confirm:${dialog.cluster.id}`,
        () => api.confirmCluster(dialog.cluster.id, { new_name: cleaned }),
        `Confirmed as “${cleaned}”.`,
        { closeDialog: true },
      );
      return;
    }
    if (dialog.type === "rename") {
      const cleaned = nameInput.trim();
      if (!cleaned) {
        setActionError("Enter a new name.");
        return;
      }
      await runMutation(
        `rename:${dialog.entity.id}`,
        () => api.renameEntity(dialog.entity.id, cleaned),
        `Renamed to “${cleaned}”.`,
        { closeDialog: true },
      );
      return;
    }
    if (!mergeTarget) {
      setActionError("Choose the person to merge into.");
      return;
    }
    const target = peopleList.find((person) => person.id === mergeTarget);
    await runMutation(
      `merge:${dialog.entity.id}`,
      () => api.mergeEntities(dialog.entity.id, mergeTarget),
      `Merged “${dialog.entity.name}” into “${target?.name ?? mergeTarget}”.`,
      { closeDialog: true },
    );
  };

  const handleAssign = async (cluster: FaceCluster) => {
    const targetId = assignChoice[cluster.id];
    if (!targetId) {
      setActionError("Choose an existing person to assign this cluster to.");
      return;
    }
    const target = peopleList.find((person) => person.id === targetId);
    await runMutation(
      `assign:${cluster.id}`,
      () => api.assignCluster(cluster.id, targetId),
      `Assigned to ${target?.name ?? targetId}.`,
    );
  };

  const handleIgnore = async (cluster: FaceCluster) => {
    await runMutation(
      `ignore:${cluster.id}`,
      () => api.ignoreCluster(cluster.id),
      "Ignored this face cluster.",
    );
  };

  const handleSplit = async (cluster: FaceCluster) => {
    const selected = splitSelection[cluster.id] ?? [];
    if (selected.length === 0) {
      setActionError("Select at least one face observation to split.");
      return;
    }
    const ok = await runMutation(
      `split:${cluster.id}`,
      () => api.splitCluster(cluster.id, selected),
      `Split ${selected.length} ${selected.length === 1 ? "face observation" : "face observations"} into a new cluster.`,
    );
    if (ok) {
      setSplitSelection((previous) => ({ ...previous, [cluster.id]: [] }));
    }
  };

  const toggleObservation = (clusterId: string, observationId: string) => {
    setSplitSelection((previous) => {
      const current = previous[clusterId] ?? [];
      return {
        ...previous,
        [clusterId]: current.includes(observationId)
          ? current.filter((id) => id !== observationId)
          : [...current, observationId],
      };
    });
  };

  const otherPeople = dialog?.type === "merge"
    ? peopleList.filter((person) => person.id !== dialog.entity.id)
    : [];

  return (
    <>
      <AppHeader />
      <main id="main-content" className="page">
        <div className="page-head">
          <div className="page-head-copy">
            <p className="page-kicker">Master mapping</p>
            <h1 className="page-title">People</h1>
            <p className="page-lede">
              Review unnamed face clusters and confirm them as people — or match them to
              an existing person. Nothing is named automatically; every mapping is an
              explicit human action.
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

        {loadError ? (
          <div className="error-panel" role="alert">
            <div>
              <p className="error-title">Could not load people and clusters</p>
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
              <p className="error-title">The mapping change could not be saved</p>
              <p className="error-copy">{actionError}</p>
            </div>
          </div>
        ) : null}

        {notice ? (
          <p className="form-success review-notice" role="status">
            {notice}
          </p>
        ) : null}

        {loading && clusters === null ? (
          <p className="loading-note" role="status">
            Loading face clusters and people…
          </p>
        ) : null}

        <section className="review-panel" aria-labelledby="review-clusters-heading">
          <div className="section-head">
            <div>
              <h2 className="section-title" id="review-clusters-heading">
                Unnamed face clusters
              </h2>
              <p className="section-sub">
                {candidateClusters.length === 0
                  ? "No candidate clusters are waiting for review."
                  : `${candidateClusters.length} candidate ${candidateClusters.length === 1 ? "cluster" : "clusters"} awaiting review`}
              </p>
            </div>
          </div>

          {candidateClusters.length === 0 && !loading ? (
            <p className="none-text">New face clusters will appear here for human review.</p>
          ) : (
            <div className="cluster-grid">
              {candidateClusters.map((cluster, index) => {
                const label = clusterLabel(index);
                const selectedObservations = splitSelection[cluster.id] ?? [];
                const isPending =
                  pending === `confirm:${cluster.id}` ||
                  pending === `assign:${cluster.id}` ||
                  pending === `ignore:${cluster.id}` ||
                  pending === `split:${cluster.id}`;
                return (
                  <article
                    key={cluster.id}
                    className="cluster-card"
                    aria-labelledby={`cluster-${cluster.id}-title`}
                  >
                    <div className="cluster-head">
                      <div>
                        <h3 className="cluster-title" id={`cluster-${cluster.id}-title`}>
                          {label}
                        </h3>
                        <p className="cluster-meta">
                          Unnamed · candidate · {cluster.face_count}{" "}
                          {cluster.face_count === 1 ? "face" : "faces"} across{" "}
                          {cluster.item_count} {cluster.item_count === 1 ? "item" : "items"}
                          {cluster.created_at ? ` · detected ${formatDate(cluster.created_at)}` : ""}
                        </p>
                      </div>
                      <span className="chip chip-amber">Needs review</span>
                    </div>

                    {cluster.observations.length > 0 ? (
                      <ul className="observation-list">
                        {cluster.observations.map((observation) => (
                          <li key={observation.id} className="observation-row">
                            <label className="observation-select">
                              <input
                                type="checkbox"
                                checked={selectedObservations.includes(observation.id)}
                                onChange={() => toggleObservation(cluster.id, observation.id)}
                                aria-label={`Select face observation ${observation.id}`}
                                disabled={isPending}
                              />
                            </label>
                            <img
                              className="observation-thumb"
                              src={`/api/items/${encodeURIComponent(observation.item_id)}/thumbnail`}
                              alt={`Item poster with face evidence from item ${observation.item_id}`}
                              loading="lazy"
                            />
                            <div className="observation-meta">
                              {observation.frame_time_s !== null ? (
                                <span>Frame at {formatDuration(observation.frame_time_s)}</span>
                              ) : null}
                              {observation.det_score !== null ? (
                                <span>Detection {observation.det_score.toFixed(2)}</span>
                              ) : null}
                              {Array.isArray(observation.bbox) &&
                              observation.bbox.length === 4 &&
                              observation.bbox.every((value) => Number.isFinite(value)) ? (
                                <span>
                                  Bounding box [x, y, w, h]{" "}
                                  {observation.bbox.map((value) => value.toFixed(2)).join(", ")}
                                </span>
                              ) : null}
                              <span>Item {observation.item_id}</span>
                            </div>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="none-text">No face observations are attached to this cluster.</p>
                    )}

                    <div className="cluster-actions">
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() => openDialog({ type: "confirm", cluster })}
                        disabled={isPending}
                      >
                        Confirm as new person
                      </button>

                      <div className="inline-assign">
                        <label
                          className="sr-only"
                          htmlFor={`assign-${cluster.id}`}
                        >
                          Assign unnamed cluster to existing person
                        </label>
                        <select
                          id={`assign-${cluster.id}`}
                          className="table-select"
                          value={assignChoice[cluster.id] ?? ""}
                          onChange={(event) =>
                            setAssignChoice((previous) => ({
                              ...previous,
                              [cluster.id]: event.target.value,
                            }))
                          }
                          disabled={isPending || peopleList.length === 0}
                        >
                          <option value="">
                            {peopleList.length === 0
                              ? "No confirmed people yet"
                              : "Assign unnamed cluster to existing person…"}
                          </option>
                          {peopleList.map((person) => (
                            <option key={person.id} value={person.id}>
                              {person.name}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => void handleAssign(cluster)}
                          disabled={isPending || !assignChoice[cluster.id]}
                        >
                          Assign to person
                        </button>
                      </div>

                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => void handleSplit(cluster)}
                        disabled={isPending || selectedObservations.length === 0}
                      >
                        Split selected faces
                      </button>
                      <button
                        type="button"
                        className="btn btn-danger-quiet btn-sm"
                        onClick={() => void handleIgnore(cluster)}
                        disabled={isPending}
                      >
                        Ignore cluster
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </section>

        <section
          className="review-panel"
          aria-labelledby="confirmed-people-heading"
        >
          <div className="section-head">
            <div>
              <h2 className="section-title" id="confirmed-people-heading">
                Confirmed people
              </h2>
              <p className="section-sub">
                Only human-confirmed canonical people appear here. Rename or merge
                duplicates without losing aliases.
              </p>
            </div>
          </div>

          {peopleList.length === 0 && !loading ? (
            <p className="none-text">No confirmed people yet.</p>
          ) : (
            <ul className="entity-list">
              {peopleList.map((person) => (
                <li key={person.id} className="entity-row">
                  <div className="entity-copy">
                    <strong className="entity-name">{person.name}</strong>
                    <span className="entity-meta">
                      Person{person.aliases.length > 0 ? ` · aliases: ${person.aliases.join(", ")}` : ""}
                    </span>
                  </div>
                  <div className="entity-actions">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      aria-label={`Rename ${person.name}`}
                      onClick={() => openDialog({ type: "rename", entity: person }, person.name)}
                      disabled={pending !== null}
                    >
                      Rename
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      aria-label={`Merge ${person.name}`}
                      onClick={() => openDialog({ type: "merge", entity: person })}
                      disabled={pending !== null || peopleList.length < 2}
                    >
                      Merge
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}

          {confirmedClusters.length > 0 ? (
            <div className="confirmed-cluster-note">
              <h3 className="section-label">Confirmed face clusters</h3>
              <ul className="confirmed-cluster-list">
                {confirmedClusters.map((cluster) => (
                  <li key={cluster.id}>
                    <span className="chip chip-sage">
                      {cluster.entity_name ?? "Confirmed person"} · {cluster.face_count}{" "}
                      {cluster.face_count === 1 ? "face" : "faces"}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </section>
      </main>

      {dialog ? (
        <Dialog
          titleId="people-dialog-title"
          title={
            dialog.type === "confirm"
              ? "Confirm as new person"
              : dialog.type === "rename"
                ? "Rename person"
                : "Merge person"
          }
          onClose={closeDialog}
        >
          <form className="dialog-form" onSubmit={(event) => void handleDialogSubmit(event)}>
            {dialog.type === "confirm" ? (
              <>
                <p className="panel-intro">
                  Give this unnamed face cluster a person name. It becomes a confirmed
                  person immediately and can be undone from History.
                </p>
                <div className="form-field">
                  <label className="field-label" htmlFor="confirm-person-name">
                    Person name
                  </label>
                  <input
                    id="confirm-person-name"
                    className="text-input"
                    type="text"
                    value={nameInput}
                    onChange={(event) => setNameInput(event.target.value)}
                    autoComplete="off"
                    data-autofocus
                    disabled={pending !== null}
                  />
                </div>
              </>
            ) : null}

            {dialog.type === "rename" ? (
              <>
                <p className="panel-intro">
                  Rename <strong>{dialog.entity.name}</strong>. The old name stays as an
                  alias for search.
                </p>
                <div className="form-field">
                  <label className="field-label" htmlFor="rename-person-name">
                    New name
                  </label>
                  <input
                    id="rename-person-name"
                    className="text-input"
                    type="text"
                    value={nameInput}
                    onChange={(event) => setNameInput(event.target.value)}
                    autoComplete="off"
                    data-autofocus
                    disabled={pending !== null}
                  />
                </div>
              </>
            ) : null}

            {dialog.type === "merge" ? (
              <>
                <p className="panel-intro">
                  Merge <strong>{dialog.entity.name}</strong> into another person. The
                  source name becomes an alias; tags and confirmed clusters move to the
                  target. This can be undone from History.
                </p>
                <div className="form-field">
                  <label className="field-label" htmlFor="merge-person-target">
                    Merge into
                  </label>
                  <select
                    id="merge-person-target"
                    className="table-select"
                    value={mergeTarget}
                    onChange={(event) => setMergeTarget(event.target.value)}
                    data-autofocus
                    disabled={pending !== null}
                  >
                    <option value="">Select a person…</option>
                    {otherPeople.map((person) => (
                      <option key={person.id} value={person.id}>
                        {person.name}
                      </option>
                    ))}
                  </select>
                </div>
              </>
            ) : null}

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
                  : dialog.type === "confirm"
                    ? "Confirm person"
                    : dialog.type === "rename"
                      ? "Save name"
                      : "Merge people"}
              </button>
            </div>
          </form>
        </Dialog>
      ) : null}
    </>
  );
}
