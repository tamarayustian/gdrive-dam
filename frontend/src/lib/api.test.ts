import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  apiFetch,
  clearCsrfToken,
  setCsrfToken,
} from "./api";

function jsonResponse(body: unknown, status = 200) {
  const text = JSON.stringify(body);
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers({ "content-type": "application/json" }),
    text: vi.fn().mockResolvedValue(text),
  };
}

function textResponse(text: string, status = 200, contentType = "text/plain") {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers({ "content-type": contentType }),
    text: vi.fn().mockResolvedValue(text),
  };
}

const fetchMock = vi.fn();

beforeEach(() => {
  clearCsrfToken();
  setCsrfToken("csrf-123");
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

describe("apiFetch", () => {
  it("sends same-origin credentials and parses JSON for GET without CSRF", async () => {
    setCsrfToken("csrf-123");
    fetchMock.mockResolvedValue(jsonResponse({ items: [], total: 0 }));

    const result = await apiFetch<{ total: number }>("/api/search", {
      method: "GET",
    });

    expect(result).toEqual({ items: [], total: 0 });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/search");
    expect(init.credentials).toBe("same-origin");
    expect(new Headers(init.headers).get("X-CSRF-Token")).toBeNull();
  });

  it("adds the cached CSRF token header and JSON body for mutations", async () => {
    setCsrfToken("csrf-123");
    fetchMock.mockResolvedValue(jsonResponse({ change_event_id: "e1" }));

    await apiFetch("/api/tags/bulk", {
      method: "POST",
      body: { item_ids: ["a"], add: [{ kind: "action", label: "baptism" }], remove: [] },
    });

    const [, init] = fetchMock.mock.calls[0];
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("X-CSRF-Token")).toBe("csrf-123");
    expect(new Headers(init.headers).get("Content-Type")).toBe("application/json");
    expect(JSON.parse(init.body)).toEqual({
      item_ids: ["a"],
      add: [{ kind: "action", label: "baptism" }],
      remove: [],
    });
    expect(String(init.body)).not.toContain("csrf-123");
  });

  it("loads the CSRF token from /api/auth/me before a mutation when uncached", async () => {
    clearCsrfToken();
    fetchMock
      .mockResolvedValueOnce(jsonResponse({ csrf_token: "fresh-csrf" }))
      .mockResolvedValueOnce(jsonResponse({ ok: true }));

    await apiFetch("/api/tags/bulk", {
      method: "POST",
      body: { item_ids: ["a"], add: [], remove: [] },
    });

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/auth/me");
    expect(fetchMock.mock.calls[0][1].method).toBe("GET");
    const [, init] = fetchMock.mock.calls[1];
    expect(new Headers(init.headers).get("X-CSRF-Token")).toBe("fresh-csrf");
  });

  it("parses backend error envelopes into ApiError with code and message", async () => {
    setCsrfToken("csrf-123");
    fetchMock.mockResolvedValue(
      jsonResponse(
        { detail: { code: "last_maintainer", message: "At least one active maintainer must remain" } },
        409,
      ),
    );

    await expect(apiFetch("/api/admin/users/u1", { method: "PATCH", body: { role: "leader" } })).rejects.toMatchObject({
      name: "ApiError",
      status: 409,
      code: "last_maintainer",
      message: "At least one active maintainer must remain",
    });
  });

  it("handles string detail and validation error arrays without HTML leakage", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: "Item not found" }, 404));
    await expect(apiFetch("/api/items/missing")).rejects.toMatchObject({
      status: 404,
      message: "Item not found",
    });

    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        { detail: [{ loc: ["body", "email"], msg: "invalid email address", type: "value_error" }] },
        422,
      ),
    );
    await expect(apiFetch("/api/admin/users", { method: "POST", body: {} })).rejects.toMatchObject({
      status: 422,
      message: "invalid email address",
    });

    fetchMock.mockResolvedValueOnce(
      textResponse("<html><body>Internal Server Error</body></html>", 500, "text/html"),
    );
    try {
      await apiFetch("/api/search", { method: "POST", body: {} });
      throw new Error("expected failure");
    } catch (error) {
      expect(error).toBeInstanceOf(ApiError);
      const apiError = error as ApiError;
      expect(apiError.status).toBe(500);
      expect(apiError.message).not.toContain("<html");
      expect(apiError.message).toMatch(/something went wrong/i);
    }
  });

  it("returns undefined for 204 and empty responses", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: true,
      status: 204,
      headers: new Headers(),
      text: vi.fn(),
    });
    await expect(apiFetch("/api/items/a", { method: "DELETE" })).resolves.toBeUndefined();

    fetchMock.mockResolvedValueOnce({
      ok: true,
      status: 200,
      headers: new Headers(),
      text: vi.fn().mockResolvedValue(""),
    });
    await expect(apiFetch("/api/empty")).resolves.toBeUndefined();
  });

  it("preserves UndoConflict blocking details on ApiError", async () => {
    setCsrfToken("csrf-123");
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        {
          detail: {
            code: "undo_conflict",
            message: "Cannot undo because later changes depend on the same targets",
            blocking_change_ids: ["change-2"],
            conflicts: [{ change_id: "change-2", reason: "Later change overlaps" }],
          },
        },
        409,
      ),
    );
    try {
      await apiFetch("/api/history/change-1/undo", { method: "POST", body: {} });
      throw new Error("expected undo conflict");
    } catch (error) {
      expect(error).toBeInstanceOf(ApiError);
      const apiError = error as ApiError;
      expect(apiError.status).toBe(409);
      expect(apiError.code).toBe("undo_conflict");
      expect(apiError.detail.blocking_change_ids).toEqual(["change-2"]);
      expect(apiError.detail.conflicts).toEqual([
        { change_id: "change-2", reason: "Later change overlaps" },
      ]);
    }
  });

  it("public client calls omit session credentials and never load CSRF", async () => {
    clearCsrfToken();
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ items: [], total: 0, page: 1, per_page: 48, has_more: false }),
    );

    const { searchPublicLink, getPublicLink, getPublicItem } = await import("./api");
    await searchPublicLink("tok-123", {
      q: "baptism",
      person_ids: ["person-1"],
      speaker_ids: ["speaker-1"],
      ministry_group_ids: ["group-1"],
      event_tags: ["Baptism"],
      media_type: "photo",
      date_from: "2026-01-01T00:00:00Z",
      date_to: "2026-12-31T23:59:59Z",
      page: 2,
      per_page: 48,
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/public/links/tok-123/search");
    expect(init.method).toBe("POST");
    expect(init.credentials).toBe("omit");
    expect(new Headers(init.headers).get("X-CSRF-Token")).toBeNull();
    expect(JSON.parse(init.body)).toEqual({
      q: "baptism",
      person_ids: ["person-1"],
      speaker_ids: ["speaker-1"],
      ministry_group_ids: ["group-1"],
      event_tags: ["Baptism"],
      media_type: "photo",
      date_from: "2026-01-01T00:00:00Z",
      date_to: "2026-12-31T23:59:59Z",
      page: 2,
      per_page: 48,
    });
    expect(JSON.parse(init.body)).not.toHaveProperty("personIds");
    expect(JSON.parse(init.body)).not.toHaveProperty("scope_item_ids");
    expect(JSON.parse(init.body)).not.toHaveProperty("csrf_token");

    fetchMock.mockResolvedValueOnce(
      jsonResponse({ title: "Shared", download_enabled: false, facets: { people: [], speakers: [], ministry_groups: [], event_tags: [] }, items: [] }),
    );
    await getPublicLink("tok-123", 1, 48);
    const [getUrl, getInit] = fetchMock.mock.calls[1];
    expect(getUrl).toBe("/api/public/links/tok-123?page=1&per_page=48");
    expect(getInit.credentials).toBe("omit");
    expect(new Headers(getInit.headers).get("X-CSRF-Token")).toBeNull();

    fetchMock.mockResolvedValueOnce(jsonResponse({ id: "item-1" }));
    await getPublicItem("tok-123", "item-1");
    const [itemUrl, itemInit] = fetchMock.mock.calls[2];
    expect(itemUrl).toBe("/api/public/links/tok-123/items/item-1");
    expect(itemInit.credentials).toBe("omit");
    expect(new Headers(itemInit.headers).get("X-CSRF-Token")).toBeNull();
    // Public calls never fall back to /api/auth/me to fetch CSRF.
    expect(fetchMock.mock.calls.some(([calledUrl]) => calledUrl === "/api/auth/me")).toBe(false);
  });

  it("propagates abort errors unchanged instead of wrapping them as network_error", async () => {
    const controller = new AbortController();
    const abortError = Object.assign(new Error("The operation was aborted."), {
      name: "AbortError",
    });
    fetchMock.mockRejectedValueOnce(abortError);
    try {
      await apiFetch("/api/search", {
        method: "POST",
        body: {},
        signal: controller.signal,
      });
      throw new Error("expected abort rejection");
    } catch (error) {
      expect(error).toBe(abortError);
      expect(error).not.toBeInstanceOf(ApiError);
      expect((error as Error).name).toBe("AbortError");
    }

    controller.abort();
    const preAbortedError = new TypeError("fetch aborted");
    fetchMock.mockRejectedValueOnce(preAbortedError);
    try {
      await apiFetch("/api/search", {
        method: "POST",
        body: {},
        signal: controller.signal,
      });
      throw new Error("expected pre-aborted rejection");
    } catch (error) {
      expect(error).toBe(preAbortedError);
      expect(error).not.toBeInstanceOf(ApiError);
    }
  });
});
