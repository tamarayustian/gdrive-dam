import { formatDate, formatDuration } from "../lib/format";
import type { SearchHit } from "../lib/types";

interface MediaGridProps {
  items: SearchHit[];
  selectedIds: string[];
  selectable?: boolean;
  onToggleSelect: (id: string) => void;
  onOpen: (id: string) => void;
}

export function MediaGrid({
  items,
  selectedIds,
  selectable = true,
  onToggleSelect,
  onOpen,
}: MediaGridProps) {
  return (
    <ul className="media-grid" aria-label="Search results">
      {items.map((item) => {
        const selected = selectedIds.includes(item.id);
        const isVideo = item.media_type === "video";
        const eventLabel = item.events[0] ?? item.tags.find((tag) => tag.kind === "event")?.label ?? "";
        const dateLabel = formatDate(item.capture_time);
        const duration = isVideo ? formatDuration(item.duration_s) : "";
        const chips = [
          ...item.people.map((label) => ({ key: `person-${label}`, label, tone: "chip-sage" })),
          ...item.groups.map((label) => ({ key: `group-${label}`, label, tone: "chip-amber" })),
          ...item.speakers.map((label) => ({ key: `speaker-${label}`, label, tone: "chip-clay" })),
        ].slice(0, 4);
        const extraTags = item.tags
          .filter(
            (tag) =>
              !["person", "speaker", "ministry_group", "event"].includes(tag.kind) ||
              (tag.kind === "event" && tag.label !== eventLabel),
          )
          .slice(0, 3);

        return (
          <li key={item.id} className={`media-card${selected ? " is-selected" : ""}`}>
            <div className="media-poster">
              {item.thumbnail_url ? (
                <img
                  className="poster-image"
                  src={item.thumbnail_url}
                  alt=""
                  loading="lazy"
                  onError={(event) => {
                    event.currentTarget.style.visibility = "hidden";
                  }}
                />
              ) : null}
              <button
                type="button"
                className="poster-open"
                aria-label={`Preview ${item.name}`}
                onClick={() => onOpen(item.id)}
              />
              <span className="poster-badge">
                {isVideo ? (
                  <>
                    <svg width="11" height="11" viewBox="0 0 12 12" aria-hidden="true">
                      <path d="M2.5 1.8v8.4L10.2 6 2.5 1.8Z" fill="currentColor" />
                    </svg>
                    Video{duration ? ` · ${duration}` : ""}
                  </>
                ) : (
                  "Photo"
                )}
              </span>
              {selectable ? (
                <label className="card-select">
                  <input
                    type="checkbox"
                    aria-label={`Select ${item.name}`}
                    checked={selected}
                    onChange={() => onToggleSelect(item.id)}
                  />
                  <span className="card-select-box" aria-hidden="true">
                    <svg width="13" height="13" viewBox="0 0 14 14">
                      <path
                        d="M2.5 7.4 5.7 10.4 11.5 3.7"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.1"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </span>
                </label>
              ) : null}
            </div>

            <div className="media-body">
              <div className="media-meta">
                {eventLabel ? <span className="media-event">{eventLabel}</span> : null}
                {eventLabel && dateLabel ? <span aria-hidden="true">·</span> : null}
                {dateLabel ? <span className="media-date">{dateLabel}</span> : null}
              </div>
              <h3 className="media-title">
                <button type="button" className="media-title-btn" onClick={() => onOpen(item.id)}>
                  {item.name}
                </button>
              </h3>
              {chips.length > 0 || extraTags.length > 0 ? (
                <div className="media-chips">
                  {chips.map((chip) => (
                    <span key={chip.key} className={`chip ${chip.tone}`}>
                      {chip.label}
                    </span>
                  ))}
                  {extraTags.map((tag) => (
                    <span key={`tag-${tag.kind}-${tag.label}`} className="chip">
                      {tag.label}
                    </span>
                  ))}
                </div>
              ) : null}
              {item.matched_description ? (
                <p className="media-auto" aria-label="Advisory automatic match">
                  <span className="chip chip-auto">Auto</span> {item.matched_description}
                </p>
              ) : null}
            </div>
          </li>
        );
      })}
    </ul>
  );
}
