import type {
  AdminUser,
  Capabilities,
  Entity,
  FaceCluster,
  HistoryEvent,
  ItemDetail,
  LinkDetail,
  LinkSummary,
  Me,
  PublicItem,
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

export function makeFaceCluster(
  id: string,
  overrides: Partial<FaceCluster> = {},
): FaceCluster {
  return {
    id,
    status: "candidate",
    entity_id: null,
    entity_name: null,
    face_count: 1,
    item_count: 1,
    observations: [
      {
        id: `obs-${id}`,
        item_id: "item-a",
        frame_time_s: 4,
        bbox: [0.1, 0.2, 0.3, 0.4],
        det_score: 0.95,
        model: "fake-face",
      },
    ],
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    ...overrides,
  };
}

export function makeHistoryEvent(
  id: string,
  overrides: Partial<HistoryEvent> = {},
): HistoryEvent {
  return {
    id,
    scope: "tags",
    action_type: "apply_tags",
    action: "apply_tags",
    actor: {
      id: "user-team_member",
      display_name: "Tess Team",
      email: "team_member@example.org",
      role: "team_member",
    },
    actor_id: "user-team_member",
    targets: ["item-a"],
    payload: {
      targets: ["item-a"],
      added: [{ kind: "event", label: "Baptism" }],
      removed: [],
    },
    before: { items: {} },
    after: { items: {} },
    undo_of_id: null,
    undone_by_id: null,
    undone: false,
    undoable: true,
    can_undo: true,
    created_at: "2026-04-12T09:30:00+00:00",
    ...overrides,
  };
}

export function makeLinkSummary(
  id: string,
  overrides: Partial<LinkSummary> = {},
): LinkSummary {
  return {
    id,
    title: "Winter Retreat",
    public_url: "/s/token-abc",
    item_count: 2,
    status: "active",
    download_enabled: true,
    created_by: "user-team_member",
    created_by_name: "Tess Team",
    created_at: "2026-04-12T09:30:00+00:00",
    updated_by: "user-team_member",
    updated_by_name: "Tess Team",
    updated_at: "2026-04-13T10:15:00+00:00",
    last_change_note: "Initial share",
    unavailable_item_count: 0,
    ...overrides,
  };
}

export function makeLinkDetail(
  id: string,
  overrides: Partial<LinkDetail> = {},
): LinkDetail {
  const { items = [
    {
      id: "item-a",
      name: "Item A",
      mime: "image/jpeg",
      media_type: "photo",
      status: "ready",
      capture_time: "2026-04-12T09:30:00+00:00",
    },
  ], ...summary } = overrides;
  return {
    ...makeLinkSummary(id, { item_count: items.length, ...summary }),
    items,
  };
}

export function makePublicItem(
  id: string,
  name: string,
  token = "tok-abc",
  overrides: Partial<PublicItem> = {},
): PublicItem {
  return {
    id,
    name,
    mime: "image/jpeg",
    media_type: "photo",
    capture_time: "2026-04-12T09:30:00+00:00",
    duration_s: null,
    thumbnail_url: `/api/public/links/${token}/items/${id}/thumbnail`,
    stream_url: `/api/public/links/${token}/items/${id}/stream`,
    download_url: `/api/public/links/${token}/items/${id}/download`,
    tags: [],
    people: [],
    speakers: [],
    groups: [],
    events: [],
    ...overrides,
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
