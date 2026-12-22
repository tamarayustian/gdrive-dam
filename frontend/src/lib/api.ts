import type {
  AdminUser,
  BulkTagsRequest,
  BulkTagsResponse,
  Entity,
  EntityKind,
  EntityMutationResponse,
  FaceCluster,
  HistoryResponse,
  ItemDetail,
  LinkActionPayload,
  LinkCreatePayload,
  LinkDetail,
  LinkSelectionPayload,
  LinkSummary,
  LinkUpdatePayload,
  Me,
  PublicItemDetail,
  PublicLinkPage,
  PublicSearchRequest,
  PublicSearchResponse,
  SearchRequest,
  SearchResponse,
  TagFacet,
  UserCreatePayload,
  UserUpdatePayload,
} from "./types";

export const SAFE_METHODS = new Set(["GET", "HEAD", "OPTIONS", "TRACE"]);

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: Record<string, unknown>;

  constructor(
    message: string,
    status: number,
    code: string,
    detail: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

export function isAbortError(error: unknown): boolean {
  return Boolean(
    error &&
      typeof error === "object" &&
      "name" in error &&
      (error as { name?: unknown }).name === "AbortError",
  );
}

export interface ApiRequestInit extends Omit<RequestInit, "body"> {
  body?: BodyInit | Record<string, unknown> | unknown[] | null;
}

let csrfToken: string | null = null;
let csrfRequest: Promise<string | null> | null = null;

export function setCsrfToken(token: string | null): void {
  csrfToken = token && token.trim() ? token : null;
}

export function clearCsrfToken(): void {
  csrfToken = null;
  csrfRequest = null;
}

function defaultErrorMessage(status: number): string {
  if (status === 400) return "That request could not be completed.";
  if (status === 401) return "Please sign in to continue.";
  if (status === 403) return "You don’t have permission to do that.";
  if (status === 404) return "The requested item was not found.";
  if (status === 409) return "That change conflicts with existing data.";
  if (status === 422) return "Please check the submitted values and try again.";
  if (status === 429) return "Too many requests. Please wait and try again.";
  if (status >= 500) return "Something went wrong on the server. Please try again.";
  return "The request could not be completed.";
}

function looksLikeHtml(value: string): boolean {
  return /<\s*\/?\s*[a-z][^>]*>/i.test(value);
}

function extractErrorFields(
  payload: unknown,
): { code?: string; message?: string } | null {
  if (payload === null || typeof payload !== "object") return null;
  if (Array.isArray(payload)) {
    const first = payload[0];
    if (first && typeof first === "object" && "msg" in first) {
      const msg = (first as { msg?: unknown }).msg;
      if (typeof msg === "string" && msg.trim()) return { message: msg.trim() };
    }
    return null;
  }
  const root = payload as Record<string, unknown>;
  const detail = "detail" in root ? root.detail : root;
  if (typeof detail === "string") {
    const message = detail.trim();
    const code = typeof root.code === "string" ? root.code : undefined;
    return {
      ...(code ? { code } : {}),
      ...(message && !looksLikeHtml(message) ? { message } : {}),
    };
  }
  if (Array.isArray(detail)) {
    const nested = extractErrorFields(detail);
    return nested ?? { code: "validation_error" };
  }
  if (detail && typeof detail === "object") {
    const record = detail as Record<string, unknown>;
    const message =
      typeof record.message === "string" && record.message.trim() && !looksLikeHtml(record.message)
        ? record.message.trim()
        : undefined;
    const code =
      typeof record.code === "string" && record.code.trim()
        ? record.code.trim()
        : typeof root.code === "string"
          ? root.code
          : undefined;
    return { ...(code ? { code } : {}), ...(message ? { message } : {}) };
  }
  const message =
    typeof root.message === "string" && root.message.trim() && !looksLikeHtml(root.message)
      ? root.message.trim()
      : undefined;
  const code = typeof root.code === "string" ? root.code : undefined;
  return { ...(code ? { code } : {}), ...(message ? { message } : {}) };
}

function extractDetailRecord(payload: unknown): Record<string, unknown> {
  if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
    return {};
  }
  const root = payload as Record<string, unknown>;
  const detail = "detail" in root ? root.detail : root;
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    return detail as Record<string, unknown>;
  }
  return {};
}

async function toApiError(response: Response): Promise<ApiError> {
  let payload: unknown = null;
  try {
    const raw = await response.text();
    if (raw && raw.trim()) {
      try {
        payload = JSON.parse(raw);
      } catch {
        payload = null;
      }
    }
  } catch {
    payload = null;
  }
  const fields = extractErrorFields(payload) ?? {};
  const code = fields.code || `http_${response.status}`;
  const message = fields.message || defaultErrorMessage(response.status);
  return new ApiError(
    message,
    response.status,
    code,
    extractDetailRecord(payload),
  );
}

async function loadCsrfToken(): Promise<string | null> {
  if (csrfToken) return csrfToken;
  if (!csrfRequest) {
    csrfRequest = (async () => {
      try {
        const response = await fetch("/api/auth/me", {
          method: "GET",
          credentials: "same-origin",
          headers: { Accept: "application/json" },
        });
        if (!response.ok) return null;
        const raw = await response.text();
        if (!raw.trim()) return null;
        const data = JSON.parse(raw) as { csrf_token?: unknown };
        if (typeof data?.csrf_token === "string" && data.csrf_token.trim()) {
          csrfToken = data.csrf_token;
          return csrfToken;
        }
        return null;
      } catch {
        return null;
      } finally {
        csrfRequest = null;
      }
    })();
  }
  return csrfRequest;
}

interface FetchSemantics {
  csrf: boolean;
  credentials: RequestCredentials;
}

async function performFetch<T>(
  path: string,
  init: ApiRequestInit,
  semantics: FetchSemantics,
): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  const headers = new Headers(init.headers);
  if (!headers.has("Accept")) headers.set("Accept", "application/json");

  let body: BodyInit | undefined;
  if (init.body !== undefined && init.body !== null) {
    if (
      typeof init.body === "string" ||
      init.body instanceof FormData ||
      init.body instanceof Blob ||
      init.body instanceof URLSearchParams ||
      init.body instanceof ArrayBuffer ||
      ArrayBuffer.isView(init.body)
    ) {
      body = init.body as BodyInit;
    } else {
      body = JSON.stringify(init.body);
      if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
    }
  }

  if (semantics.csrf && !SAFE_METHODS.has(method)) {
    const token = csrfToken ?? (await loadCsrfToken());
    if (token) headers.set("X-CSRF-Token", token);
  }

  const { body: _ignoredBody, ...rest } = init;
  void _ignoredBody;

  let response: Response;
  try {
    response = await fetch(path, {
      ...rest,
      method,
      headers,
      body,
      credentials: semantics.credentials,
    });
  } catch (caught) {
    if (init.signal?.aborted === true || isAbortError(caught)) {
      throw caught;
    }
    throw new ApiError(
      "We couldn’t reach the server. Check your connection and try again.",
      0,
      "network_error",
    );
  }

  if (!response.ok) {
    throw await toApiError(response);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  let raw = "";
  try {
    raw = await response.text();
  } catch {
    return undefined as T;
  }
  if (!raw || !raw.trim()) {
    return undefined as T;
  }
  try {
    return JSON.parse(raw) as T;
  } catch {
    throw new ApiError(
      "The server returned an unexpected response.",
      502,
      "invalid_response",
    );
  }
}

export function apiFetch<T = unknown>(
  path: string,
  init: ApiRequestInit = {},
): Promise<T> {
  return performFetch<T>(path, init, {
    csrf: true,
    credentials: "same-origin",
  });
}

function publicFetch<T = unknown>(
  path: string,
  init: ApiRequestInit = {},
): Promise<T> {
  return performFetch<T>(path, init, {
    csrf: false,
    credentials: "omit",
  });
}

function buildQuery(params: Record<string, string | number | boolean | undefined>): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === "") continue;
    query.set(key, String(value));
  }
  const encoded = query.toString();
  return encoded ? `?${encoded}` : "";
}

export function getMe(signal?: AbortSignal): Promise<Me> {
  return apiFetch<Me>("/api/auth/me", { signal });
}

export function logout(): Promise<{ ok: boolean }> {
  return apiFetch<{ ok: boolean }>("/auth/logout", { method: "POST" });
}

export function search(body: SearchRequest, signal?: AbortSignal): Promise<SearchResponse> {
  const { ...payload } = body;
  // Explicitly never forward internal/public scope fields from the client.
  delete (payload as Record<string, unknown>).scope_item_ids;
  return apiFetch<SearchResponse>("/api/search", {
    method: "POST",
    body: payload as Record<string, unknown>,
    signal,
  });
}

export function getItem(id: string, signal?: AbortSignal): Promise<ItemDetail> {
  return apiFetch<ItemDetail>(`/api/items/${encodeURIComponent(id)}`, { signal });
}

export function listEntities(kind?: EntityKind, signal?: AbortSignal): Promise<{ entities: Entity[] }> {
  return apiFetch<{ entities: Entity[] }>(`/api/entities${buildQuery({ kind })}`, {
    signal,
  });
}

export function listTags(kind?: string, signal?: AbortSignal): Promise<{ tags: TagFacet[] }> {
  return apiFetch<{ tags: TagFacet[] }>(`/api/tags${buildQuery({ kind })}`, { signal });
}

export function bulkTags(payload: BulkTagsRequest): Promise<BulkTagsResponse> {
  return apiFetch<BulkTagsResponse>("/api/tags/bulk", {
    method: "POST",
    body: {
      item_ids: payload.item_ids,
      add: payload.add,
      remove: payload.remove,
    },
  });
}

export function listUsers(
  includeDisabled = false,
  signal?: AbortSignal,
): Promise<AdminUser[]> {
  return apiFetch<AdminUser[]>(
    `/api/admin/users${buildQuery({ include_disabled: includeDisabled })}`,
    { signal },
  );
}

export function createUser(payload: UserCreatePayload): Promise<AdminUser> {
  return apiFetch<AdminUser>("/api/admin/users", {
    method: "POST",
    body: payload as unknown as Record<string, unknown>,
  });
}

export function updateUser(
  id: string,
  payload: UserUpdatePayload,
): Promise<AdminUser> {
  return apiFetch<AdminUser>(`/api/admin/users/${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: payload as unknown as Record<string, unknown>,
  });
}

export function listFaceClusters(
  status = "all",
  signal?: AbortSignal,
): Promise<{ clusters: FaceCluster[] }> {
  return apiFetch<{ clusters: FaceCluster[] }>(
    `/api/people/clusters${buildQuery({ status })}`,
    { signal },
  );
}

export function confirmCluster(
  clusterId: string,
  payload: { new_name: string } | { existing_entity_id: string },
): Promise<{ cluster: FaceCluster; entity: Entity | null; change_event_id: string }> {
  return apiFetch(`/api/people/clusters/${encodeURIComponent(clusterId)}/confirm`, {
    method: "POST",
    body: payload,
  });
}

export function assignCluster(
  clusterId: string,
  existingEntityId: string,
): Promise<{ cluster: FaceCluster; entity: Entity | null; change_event_id: string }> {
  return apiFetch(`/api/people/clusters/${encodeURIComponent(clusterId)}/assign`, {
    method: "POST",
    body: { existing_entity_id: existingEntityId },
  });
}

export function ignoreCluster(
  clusterId: string,
): Promise<{ cluster: FaceCluster; change_event_id: string }> {
  return apiFetch(`/api/people/clusters/${encodeURIComponent(clusterId)}/ignore`, {
    method: "POST",
    body: {},
  });
}

export function splitCluster(
  clusterId: string,
  observationIds: string[],
): Promise<{
  cluster: FaceCluster;
  new_cluster: FaceCluster;
  entity: Entity | null;
  moved_observation_ids: string[];
  change_event_id: string;
}> {
  return apiFetch(`/api/people/clusters/${encodeURIComponent(clusterId)}/split`, {
    method: "POST",
    body: { observation_ids: observationIds },
  });
}

export function createEntity(
  kind: EntityKind,
  name: string,
): Promise<EntityMutationResponse> {
  return apiFetch<EntityMutationResponse>("/api/entities", {
    method: "POST",
    body: { kind, name },
  });
}

export function renameEntity(
  id: string,
  name: string,
): Promise<EntityMutationResponse> {
  return apiFetch<EntityMutationResponse>(
    `/api/entities/${encodeURIComponent(id)}/rename`,
    { method: "POST", body: { name } },
  );
}

export function mergeEntities(
  sourceId: string,
  targetId: string,
): Promise<{
  entity: Entity;
  source_id: string | null;
  source: Entity | null;
  change_event_id: string;
}> {
  return apiFetch("/api/entities/merge", {
    method: "POST",
    body: { source_id: sourceId, target_id: targetId },
  });
}

export function getHistory(
  page = 1,
  perPage = 48,
  signal?: AbortSignal,
): Promise<HistoryResponse> {
  return apiFetch<HistoryResponse>(
    `/api/history${buildQuery({ page, per_page: perPage })}`,
    { signal },
  );
}

export function undoChange(
  changeId: string,
): Promise<{
  change_event_id: string;
  new_event_id: string;
  compensating_event_id: string;
  undone_change_event_id: string | null;
  undo_of_id: string | null;
}> {
  return apiFetch(`/api/history/${encodeURIComponent(changeId)}/undo`, {
    method: "POST",
    body: {},
  });
}

export function listLinks(signal?: AbortSignal): Promise<{ links: LinkSummary[] }> {
  return apiFetch<{ links: LinkSummary[] }>("/api/links", { signal });
}

export function getLink(id: string, signal?: AbortSignal): Promise<LinkDetail> {
  return apiFetch<LinkDetail>(`/api/links/${encodeURIComponent(id)}`, { signal });
}

export function createLink(payload: LinkCreatePayload): Promise<LinkDetail> {
  return apiFetch<LinkDetail>("/api/links", {
    method: "POST",
    body: {
      title: payload.title,
      item_ids: payload.item_ids,
      ...(payload.note !== undefined ? { note: payload.note } : {}),
    },
  });
}

export function updateLink(
  id: string,
  payload: LinkUpdatePayload,
): Promise<LinkDetail> {
  return apiFetch<LinkDetail>(`/api/links/${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: payload as unknown as Record<string, unknown>,
  });
}

export function replaceLinkSelection(
  id: string,
  payload: LinkSelectionPayload,
): Promise<LinkDetail> {
  return apiFetch<LinkDetail>(`/api/links/${encodeURIComponent(id)}/selection`, {
    method: "POST",
    body: {
      item_ids: payload.item_ids,
      ...(payload.note !== undefined ? { note: payload.note } : {}),
    },
  });
}

export function disableLink(
  id: string,
  payload: LinkActionPayload = {},
): Promise<LinkDetail> {
  return apiFetch<LinkDetail>(`/api/links/${encodeURIComponent(id)}/disable`, {
    method: "POST",
    body: payload as unknown as Record<string, unknown>,
  });
}

export function enableLink(
  id: string,
  payload: LinkActionPayload = {},
): Promise<LinkDetail> {
  return apiFetch<LinkDetail>(`/api/links/${encodeURIComponent(id)}/enable`, {
    method: "POST",
    body: payload as unknown as Record<string, unknown>,
  });
}

export function getPublicLink(
  token: string,
  page = 1,
  perPage = 48,
  signal?: AbortSignal,
): Promise<PublicLinkPage> {
  return publicFetch<PublicLinkPage>(
    `/api/public/links/${encodeURIComponent(token)}${buildQuery({
      page,
      per_page: perPage,
    })}`,
    { signal },
  );
}

export function searchPublicLink(
  token: string,
  payload: PublicSearchRequest,
  signal?: AbortSignal,
): Promise<PublicSearchResponse> {
  const safePayload: Record<string, unknown> = {
    page: payload.page ?? 1,
    per_page: payload.per_page ?? 48,
  };
  if (payload.q !== undefined && payload.q.trim()) safePayload.q = payload.q.trim();
  if (payload.person_ids?.length) safePayload.person_ids = payload.person_ids;
  if (payload.speaker_ids?.length) safePayload.speaker_ids = payload.speaker_ids;
  if (payload.ministry_group_ids?.length) {
    safePayload.ministry_group_ids = payload.ministry_group_ids;
  }
  if (payload.event_tags?.length) safePayload.event_tags = payload.event_tags;
  if (payload.media_type) safePayload.media_type = payload.media_type;
  if (payload.date_from) safePayload.date_from = payload.date_from;
  if (payload.date_to) safePayload.date_to = payload.date_to;
  return publicFetch<PublicSearchResponse>(
    `/api/public/links/${encodeURIComponent(token)}/search`,
    { method: "POST", body: safePayload, signal },
  );
}

export function getPublicItem(
  token: string,
  itemId: string,
  signal?: AbortSignal,
): Promise<PublicItemDetail> {
  return publicFetch<PublicItemDetail>(
    `/api/public/links/${encodeURIComponent(token)}/items/${encodeURIComponent(itemId)}`,
    { signal },
  );
}

export const api = {
  search,
  getItem,
  listEntities,
  listTags,
  bulkTags,
  listUsers,
  createUser,
  updateUser,
  listFaceClusters,
  confirmCluster,
  assignCluster,
  ignoreCluster,
  splitCluster,
  createEntity,
  renameEntity,
  mergeEntities,
  getHistory,
  undoChange,
  listLinks,
  getLink,
  createLink,
  updateLink,
  replaceLinkSelection,
  disableLink,
  enableLink,
  getPublicLink,
  searchPublicLink,
  getPublicItem,
};
