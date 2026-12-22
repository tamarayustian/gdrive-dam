import type { Role, TagKind } from "./types";

export const ROLE_LABELS: Record<Role, string> = {
  maintainer: "Maintainer",
  leader: "Leader",
  team_member: "Team member",
  regular_member: "Regular member",
};

export const ROLE_ORDER: Role[] = [
  "maintainer",
  "leader",
  "team_member",
  "regular_member",
];

export const TAG_KIND_LABELS: Record<TagKind, string> = {
  event: "Event",
  action: "Action",
  moment: "Moment",
  freeform: "Freeform",
  person: "Person",
  speaker: "Speaker",
  ministry_group: "Ministry group",
};

export const TAG_KIND_ORDER: TagKind[] = [
  "event",
  "action",
  "moment",
  "freeform",
  "person",
  "speaker",
  "ministry_group",
];

export function actorDisplayName(
  name: string | null | undefined,
  id: string | null | undefined,
): string {
  const cleanedName = typeof name === "string" ? name.trim() : "";
  if (cleanedName) return cleanedName;
  const cleanedId = typeof id === "string" ? id.trim() : "";
  return cleanedId || "unknown";
}

export function roleLabel(role: Role | string | null | undefined): string {
  if (!role) return "";
  return ROLE_LABELS[role as Role] ?? role;
}

export function tagKindLabel(kind: TagKind | string): string {
  return TAG_KIND_LABELS[kind as TagKind] ?? kind;
}

export function isEntityTagKind(kind: TagKind): kind is "person" | "speaker" | "ministry_group" {
  return kind === "person" || kind === "speaker" || kind === "ministry_group";
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

export function formatDateTime(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

export function absolutePublicUrl(pathOrUrl: string): string {
  if (/^https?:\/\//i.test(pathOrUrl)) return pathOrUrl;
  const origin =
    typeof window !== "undefined" && window.location.origin
      ? window.location.origin.replace(/\/+$/, "")
      : "";
  if (!origin) return pathOrUrl;
  const cleanedPath = pathOrUrl.replace(/^\/+/, "");
  return `${origin}/${cleanedPath}`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "";
  const total = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  if (minutes >= 60) {
    const hours = Math.floor(minutes / 60);
    return `${hours}:${String(minutes % 60).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
  }
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[index]}`;
}

export function initials(displayName: string | null | undefined, email = ""): string {
  const source = (displayName?.trim() || email).trim();
  if (!source) return "?";
  const parts = source.split(/[\s@._-]+/).filter(Boolean);
  if (parts.length === 0) return source.slice(0, 1).toUpperCase();
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
}

export function errorMessage(error: unknown): string {
  if (error && typeof error === "object" && "message" in error) {
    const message = (error as { message?: unknown }).message;
    if (typeof message === "string" && message.trim()) return message;
  }
  if (typeof error === "string" && error.trim()) return error;
  return "Something went wrong. Please try again.";
}
