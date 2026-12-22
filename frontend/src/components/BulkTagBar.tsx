import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { errorMessage, isEntityTagKind, TAG_KIND_LABELS, TAG_KIND_ORDER, tagKindLabel } from "../lib/format";
import type {
  BulkTagsRequest,
  BulkTagsResponse,
  Entity,
  TagKind,
  TagOp,
} from "../lib/types";

interface BulkTagBarProps {
  selectedIds: string[];
  entities: Entity[];
  onClearSelection: () => void;
  onApplied: (info: {
    mode: "add" | "remove";
    kind: TagKind;
    count: number;
  }) => void | Promise<void>;
}

export function BulkTagBar({
  selectedIds,
  entities,
  onClearSelection,
  onApplied,
}: BulkTagBarProps) {
  const [kind, setKind] = useState<TagKind>("action");
  const [operation, setOperation] = useState<"add" | "remove">("add");
  const [labelValue, setLabelValue] = useState("");
  const [entityId, setEntityId] = useState("");
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const entityKind = isEntityTagKind(kind);
  const kindEntities = entityKind
    ? entities.filter((entity) => entity.kind === kind)
    : [];

  useEffect(() => {
    setEntityId("");
    setError(null);
    setSuccess(null);
  }, [kind]);

  useEffect(() => {
    setSuccess(null);
  }, [selectedIds]);

  if (selectedIds.length === 0) return null;

  const canApply =
    !applying &&
    selectedIds.length > 0 &&
    (entityKind ? Boolean(entityId) : Boolean(labelValue.trim()));

  const handleApply = async () => {
    if (!canApply) return;
    setApplying(true);
    setError(null);
    setSuccess(null);

    const op: TagOp = entityKind
      ? { kind, entity_id: entityId }
      : { kind, label: labelValue.trim() };
    const payload: BulkTagsRequest = {
      item_ids: [...selectedIds],
      add: operation === "add" ? [op] : [],
      remove: operation === "remove" ? [op] : [],
    };

    try {
      const result: BulkTagsResponse = await api.bulkTags(payload);
      const noun = selectedIds.length === 1 ? "item" : "items";
      const verb = operation === "add" ? "Tag added to" : "Tag removed from";
      const valueLabel = entityKind
        ? kindEntities.find((entity) => entity.id === entityId)?.name ?? tagKindLabel(kind)
        : labelValue.trim();
      setSuccess(`${verb} ${selectedIds.length} ${noun}: “${valueLabel}”.`);
      if (entityKind) setEntityId("");
      else setLabelValue("");
      void result;
      await onApplied({ mode: operation, kind, count: selectedIds.length });
    } catch (caught) {
      setError(errorMessage(caught));
    } finally {
      setApplying(false);
    }
  };

  return (
    <section className="batch-bar" aria-label="Bulk tagging">
      <div className="batch-count">
        <strong>{selectedIds.length}</strong>
        <span>{selectedIds.length === 1 ? "item selected" : "items selected"}</span>
        <button
          type="button"
          className="btn btn-ghost btn-sm batch-clear"
          onClick={onClearSelection}
          disabled={applying}
        >
          Clear selection
        </button>
      </div>

      <div className="batch-controls">
        <div className="batch-group">
          <div className="batch-group-copy">
            <div className="batch-group-label">Tag these items</div>
            <p className="batch-group-help">Applies descriptive tags only.</p>
          </div>
          <div className="batch-fields">
            <div className="form-field">
              <label className="field-label" htmlFor="bulk-tag-kind">
                Tag kind
              </label>
              <select
                id="bulk-tag-kind"
                className="table-select batch-select"
                value={kind}
                onChange={(event) => setKind(event.target.value as TagKind)}
                disabled={applying}
              >
                {TAG_KIND_ORDER.map((tagKind) => (
                  <option key={tagKind} value={tagKind}>
                    {TAG_KIND_LABELS[tagKind]}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-field">
              <label className="field-label" htmlFor={entityKind ? "bulk-tag-entity" : "bulk-tag-value"}>
                {entityKind ? `Confirmed ${tagKindLabel(kind)}` : "Tag value"}
              </label>
              {entityKind ? (
                <select
                  id="bulk-tag-entity"
                  className="table-select batch-value"
                  value={entityId}
                  onChange={(event) => setEntityId(event.target.value)}
                  disabled={applying}
                >
                  <option value="">
                    {kindEntities.length === 0
                      ? "No confirmed entities available"
                      : `Select confirmed ${tagKindLabel(kind).toLowerCase()}…`}
                  </option>
                  {kindEntities.map((entity) => (
                    <option key={entity.id} value={entity.id}>
                      {entity.name}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id="bulk-tag-value"
                  className="text-input batch-value"
                  type="text"
                  placeholder="Tag value"
                  value={labelValue}
                  onChange={(event) => setLabelValue(event.target.value)}
                  maxLength={500}
                  disabled={applying}
                />
              )}
            </div>

            <div className="form-field">
              <span className="field-label">Operation</span>
              <div className="segmented" role="group" aria-label="Tag operation">
                <button
                  type="button"
                  className="seg-btn"
                  aria-pressed={operation === "add"}
                  onClick={() => {
                    setOperation("add");
                    setError(null);
                    setSuccess(null);
                  }}
                  disabled={applying}
                >
                  Add
                </button>
                <button
                  type="button"
                  className="seg-btn"
                  aria-pressed={operation === "remove"}
                  onClick={() => {
                    setOperation("remove");
                    setError(null);
                    setSuccess(null);
                  }}
                  disabled={applying}
                >
                  Remove
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="batch-apply">
        <button
          type="button"
          className="btn btn-primary btn-lg"
          onClick={() => void handleApply()}
          disabled={!canApply}
        >
          {applying ? "Applying…" : "Apply tags"}
        </button>
        {success ? (
          <p className="form-success batch-message" role="status">
            {success}
          </p>
        ) : null}
        {error ? (
          <p className="form-error batch-message" role="alert">
            {error}
          </p>
        ) : null}
      </div>
    </section>
  );
}
