import type {
  AdminUser,
  Capabilities,
  Entity,
  ItemDetail,
  Me,
  Role,
  SearchHit,
} from "../lib/types";

export function capabilitiesFor(role: Role): Capabilities {
  return {
    manage_allowlist: role === "maintainer" || role === "leader",
    manage_system: role === "maintainer",
    use_library: true,
    edit_library: true,
    manage_links: role !== "regular_member",
    undo: role !== "regular_member",
  };
}

export function makeMe(role: Role = "maintainer", overrides: Partial<Me> = {}): Me {
  const label =
    role === "maintainer"
      ? "Mara Maintainer"
      : role === "leader"
        ? "Lee Leader"
        : role === "team_member"
          ? "Tess Team"
          : "Rae Regular";
  return {
    id: `user-${role}`,
    email: `${role}@example.org`,
    display_name: label,
    role,
    capabilities: capabilitiesFor(role),
    csrf_token: "test-csrf-token",
    ...overrides,
  };
}

export function makeItem(id: string, name: string, overrides: Partial<SearchHit> = {}): SearchHit {
  return {
    id,
    drive_file_id: `drive-${id}`,
    name,
    mime: "image/jpeg",
    media_type: "photo",
    capture_time: "2026-04-12T09:30:00+00:00",
    duration_s: null,
    drive_url: `https://drive.google.com/file/d/drive-${id}/view`,
    thumbnail_url: `/api/items/${id}/thumbnail`,
    stream_url: `/api/items/${id}/stream`,
    download_url: `/api/items/${id}/download`,
    tags: [],
    people: [],
    speakers: [],
    groups: [],
    events: [],
    score: 0.9,
    matched_description: null,
    matched_frame_time_s: null,
    matched_tags: [],
    ...overrides,
  };
}

export function makeDetail(id: string, name: string, overrides: Partial<ItemDetail> = {}): ItemDetail {
  const base = makeItem(id, name);
  return {
    ...base,
    size_bytes: 2_400_000,
    capture_time_source: "exif",
    created_time: "2026-04-12T10:00:00+00:00",
    modified_time: "2026-04-12T10:05:00+00:00",
    indexed_at: "2026-04-12T10:10:00+00:00",
    annotations: [],
    faces: [],
    artifacts: [],
    ...overrides,
  };
}

export function makeEntity(id: string, kind: Entity["kind"], name: string): Entity {
  return {
    id,
    kind,
    name,
    status: "active",
    merged_into_id: null,
    aliases: [],
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
  };
}

export function makeAdminUser(
  id: string,
  email: string,
  role: Role,
  overrides: Partial<AdminUser> = {},
): AdminUser {
  return {
    id,
    email,
    display_name: null,
    role,
    status: "active",
    approved_by_id: null,
    approved_at: null,
    last_login_at: null,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    ...overrides,
  };
}
