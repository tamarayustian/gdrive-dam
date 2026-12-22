export type Role = "maintainer" | "leader" | "team_member" | "regular_member";

export interface Capabilities {
  manage_allowlist: boolean;
  manage_system: boolean;
  use_library: boolean;
  edit_library: boolean;
  manage_links: boolean;
  undo: boolean;
}

export interface Me {
  id: string;
  email: string;
  display_name: string | null;
  role: Role;
  capabilities: Capabilities;
  csrf_token: string;
}

export type MediaType = "photo" | "video";

/** API face bbox contract: [x, y, w, h] normalized 0..1, or null when unavailable. */
export type BBox = [number, number, number, number];

export type EntityKind = "person" | "speaker" | "ministry_group";

export interface Entity {
  id: string;
  kind: EntityKind;
  name: string;
  status: string;
  merged_into_id: string | null;
  aliases: string[];
  created_at: string | null;
  updated_at: string | null;
}

export type TagKind =
  | "event"
  | "action"
  | "moment"
  | "freeform"
  | "person"
  | "speaker"
  | "ministry_group";

export type LabelTagKind = "event" | "action" | "moment" | "freeform";

export type EntityTagKind = "person" | "speaker" | "ministry_group";

export interface ItemTag {
  kind: TagKind;
  label: string;
}

export interface ItemSummary {
  id: string;
  drive_file_id: string;
  name: string;
  mime: string;
  media_type: MediaType | string;
  capture_time: string | null;
  duration_s: number | null;
  drive_url: string;
  thumbnail_url: string;
  stream_url: string;
  download_url: string | null;
  tags: ItemTag[];
  people: string[];
  speakers: string[];
  groups: string[];
  events: string[];
}

export interface SearchHit extends ItemSummary {
  score: number;
  matched_description: string | null;
  matched_frame_time_s: number | null;
  matched_tags: string[];
}

export interface SearchResponse {
  items: SearchHit[];
  total: number;
  page: number;
  per_page: number;
}

export interface SearchRequest {
  q?: string;
  person_ids?: string[];
  speaker_ids?: string[];
  ministry_group_ids?: string[];
  event_tags?: string[];
  media_type?: MediaType;
  date_from?: string;
  date_to?: string;
  page?: number;
  per_page?: number;
}

export interface AutoAnnotation {
  id: string;
  description: string;
  segment_start_s: number | null;
  segment_end_s: number | null;
  model: string | null;
  prompt_version: string | null;
  advisory: boolean;
}

export interface ItemFace {
  id: string;
  frame_time_s: number | null;
  bbox: BBox | null;
  det_score: number | null;
  model: string | null;
  cluster_status: string | null;
  confirmed_person: string | null;
}

export interface MediaArtifact {
  kind: string;
  width: number | null;
  height: number | null;
  duration_s: number | null;
  frame_time_s: number | null;
  model_version: string | null;
  url: string | null;
}

export interface ItemDetail extends ItemSummary {
  size_bytes: number | null;
  capture_time_source: string | null;
  created_time: string | null;
  modified_time: string | null;
  indexed_at: string | null;
  annotations: AutoAnnotation[];
  faces: ItemFace[];
  artifacts: MediaArtifact[];
}

export interface TagOp {
  kind: TagKind;
  label?: string;
  entity_id?: string;
}

export interface BulkTagsRequest {
  item_ids: string[];
  add: TagOp[];
  remove: TagOp[];
}

export interface BulkTagsResponse {
  change_event_id: string;
  item_ids: string[];
  created: unknown[];
  added: unknown[];
  removed: unknown[];
  tags: Record<string, unknown>;
}

export interface TagFacet {
  kind: TagKind;
  label: string;
  entity_id: string | null;
  item_count: number;
}

export interface AdminUser {
  id: string;
  email: string;
  display_name: string | null;
  role: Role;
  status: "active" | "disabled" | string;
  approved_by_id: string | null;
  approved_at: string | null;
  last_login_at: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface UserCreatePayload {
  email: string;
  role: Role;
  display_name?: string | null;
}

export interface UserUpdatePayload {
  role?: Role;
  status?: "active" | "disabled";
}

export interface FaceObservation {
  id: string;
  item_id: string;
  frame_time_s: number | null;
  bbox: BBox | null;
  det_score: number | null;
  model: string | null;
}

export interface FaceCluster {
  id: string;
  status: string;
  entity_id: string | null;
  entity_name: string | null;
  face_count: number;
  item_count: number;
  observations: FaceObservation[];
  created_at: string | null;
  updated_at: string | null;
}

export interface EntityMutationResponse {
  entity: Entity;
  change_event_id: string;
}

export interface HistoryActor {
  id: string;
  display_name: string | null;
  email: string | null;
  role: string | null;
}

export interface HistoryEvent {
  id: string;
  scope: string;
  action_type: string;
  action: string;
  actor: HistoryActor;
  actor_id: string;
  targets: string[];
  payload: Record<string, unknown>;
  before: Record<string, unknown> | null;
  after: Record<string, unknown> | null;
  undo_of_id: string | null;
  undone_by_id: string | null;
  undone: boolean;
  undoable: boolean;
  can_undo: boolean;
  created_at: string | null;
}

export interface HistoryResponse {
  events: HistoryEvent[];
  total: number;
  page: number;
  per_page: number;
  has_more: boolean;
}

export interface LinkSummary {
  id: string;
  title: string;
  public_url: string;
  item_count: number;
  status: string;
  download_enabled: boolean;
  created_by: string | null;
  created_by_name: string | null;
  created_at: string | null;
  updated_by: string | null;
  updated_by_name: string | null;
  updated_at: string | null;
  last_change_note: string | null;
  /** Ready-visible snapshot items hidden because the item became non-ready/trashed. */
  unavailable_item_count: number;
}

export interface LinkSnapshotItem {
  id: string;
  name: string;
  mime: string;
  media_type: string;
  status: string;
  capture_time: string | null;
}

export interface LinkDetail extends LinkSummary {
  items: LinkSnapshotItem[];
}

export interface LinkCreatePayload {
  title: string;
  item_ids: string[];
  note?: string;
}

export interface LinkUpdatePayload {
  title?: string;
  download_enabled?: boolean;
  note?: string;
}

export interface LinkSelectionPayload {
  item_ids: string[];
  note?: string;
}

export interface LinkActionPayload {
  note?: string;
}

export interface PublicItem {
  id: string;
  name: string;
  mime: string;
  media_type: string;
  capture_time: string | null;
  duration_s: number | null;
  thumbnail_url: string;
  stream_url: string;
  download_url: string | null;
  tags: ItemTag[];
  people: string[];
  speakers: string[];
  groups: string[];
  events: string[];
  score?: number;
  matched_description?: string | null;
  matched_frame_time_s?: number | null;
  matched_tags?: string[];
}

export interface PublicItemDetail extends PublicItem {
  size_bytes: number | null;
  capture_time_source: string | null;
  created_time: string | null;
  modified_time: string | null;
  indexed_at: string | null;
  annotations: AutoAnnotation[];
  faces: ItemFace[];
  artifacts: MediaArtifact[];
}

export interface PublicFacetEntity {
  id: string;
  name: string;
  label: string;
}

export interface PublicFacets {
  people: PublicFacetEntity[];
  speakers: PublicFacetEntity[];
  ministry_groups: PublicFacetEntity[];
  event_tags: string[];
}

export interface PublicLinkPage {
  title: string;
  download_enabled: boolean;
  total: number;
  page: number;
  per_page: number;
  has_more: boolean;
  facets: PublicFacets;
  items: PublicItem[];
}

export interface PublicSearchResponse {
  items: PublicItem[];
  total: number;
  page: number;
  per_page: number;
  has_more: boolean;
}

export interface PublicSearchRequest {
  q?: string;
  person_ids?: string[];
  speaker_ids?: string[];
  ministry_group_ids?: string[];
  event_tags?: string[];
  media_type?: MediaType;
  date_from?: string;
  date_to?: string;
  page?: number;
  per_page?: number;
}
