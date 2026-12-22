import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { ApiError } from "./lib/api";
import { makeAdminUser, makeItem, makeMe } from "./test/fixtures";

const mocks = vi.hoisted(() => ({
  api: {
    search: vi.fn(),
    getItem: vi.fn(),
    listEntities: vi.fn(),
    listTags: vi.fn(),
    bulkTags: vi.fn(),
    listUsers: vi.fn(),
    createUser: vi.fn(),
    updateUser: vi.fn(),
  },
  apiFetch: vi.fn(),
}));

vi.mock("./lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
  mocks.apiFetch.mockReset();
  mocks.api.search.mockResolvedValue({ items: [], total: 0, page: 1, per_page: 24 });
  mocks.api.listEntities.mockResolvedValue({ entities: [] });
  mocks.api.listTags.mockResolvedValue({ tags: [] });
  mocks.api.listUsers.mockResolvedValue([]);
});

describe("App auth and route guards", () => {
  it("shows the sign-in page for unauthenticated visitors without library API calls", async () => {
    mocks.apiFetch.mockRejectedValueOnce(
      new ApiError("Authentication required", 401, "unauthenticated"),
    );
    render(<App />);

    expect(await screen.findByRole("heading", { name: /Sign in to the film library/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Sign in with Google/i })).toHaveAttribute(
      "href",
      "/auth/google/login",
    );
    expect(document.querySelector('input[type="password"]')).toBeNull();
    expect(mocks.api.search).not.toHaveBeenCalled();
    expect(mocks.api.listEntities).not.toHaveBeenCalled();
    expect(mocks.api.listUsers).not.toHaveBeenCalled();
  });

  it("shows a disabled-account denial with no library API calls", async () => {
    mocks.apiFetch.mockRejectedValueOnce(
      new ApiError("This account is not active", 403, "account_disabled"),
    );
    render(<App />);

    expect(await screen.findByText(/account has been disabled/i)).toBeInTheDocument();
    expect(screen.getAllByText(/maintainer or leader/i).length).toBeGreaterThan(0);
    expect(screen.queryByRole("link", { name: /Sign in with Google/i })).toBeNull();
    expect(mocks.api.search).not.toHaveBeenCalled();
    expect(mocks.api.listUsers).not.toHaveBeenCalled();
  });

  it("renders a denial for any 403 even when the backend provides no code", async () => {
    mocks.apiFetch.mockRejectedValueOnce(
      new ApiError("Access is pending administrator review", 403, ""),
    );
    render(<App />);

    expect(await screen.findByText("Access was not granted")).toBeInTheDocument();
    expect(screen.getByText("Access is pending administrator review")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Sign in with Google/i })).toBeNull();
    expect(mocks.api.search).not.toHaveBeenCalled();
    expect(mocks.api.listUsers).not.toHaveBeenCalled();
  });

  it("explains allowlist approval on the login denial page", async () => {
    window.history.replaceState(null, "", "/login?error=not_approved");
    mocks.apiFetch.mockRejectedValueOnce(
      new ApiError("Authentication required", 401, "unauthenticated"),
    );
    render(<App />);

    expect(await screen.findByText(/isn.t on the approved list/i)).toBeInTheDocument();
    expect(screen.getAllByText(/maintainer or leader/i).length).toBeGreaterThan(0);
    expect(mocks.api.search).not.toHaveBeenCalled();
  });

  it("hides admin navigation and denies /admin/users for regular members without admin API calls", async () => {
    window.history.replaceState(null, "", "/admin/users");
    mocks.apiFetch.mockResolvedValue(makeMe("regular_member"));
    render(<App />);

    expect(await screen.findByText(/Access restricted/i)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Users.*access/i })).toBeNull();
    expect(screen.queryByText("Add approved user")).toBeNull();
    expect(mocks.api.listUsers).not.toHaveBeenCalled();
    expect(mocks.api.search).not.toHaveBeenCalled();
    expect(mocks.api.createUser).not.toHaveBeenCalled();
  });

  it("renders the library for an approved member and hides admin nav for team members", async () => {
    mocks.api.search.mockResolvedValue({
      items: [makeItem("item-a", "Item A")],
      total: 1,
      page: 1,
      per_page: 24,
    });
    mocks.apiFetch.mockResolvedValue(makeMe("team_member"));
    render(<App />);

    expect(await screen.findByText("Item A")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Users.*access/i })).toBeNull();
    expect(screen.getByRole("button", { name: /Sign out/i })).toBeInTheDocument();
  });

  it("allows leaders to open /admin/users while making no library search calls", async () => {
    window.history.replaceState(null, "", "/admin/users");
    mocks.apiFetch.mockResolvedValue(makeMe("leader"));
    mocks.api.listUsers.mockResolvedValue([
      makeAdminUser("u-member", "member@example.org", "regular_member", {
        display_name: "Rae Regular",
      }),
    ]);
    render(<App />);

    expect(await screen.findByRole("heading", { name: /Users.*access/i })).toBeInTheDocument();
    expect(await screen.findByText("Rae Regular")).toBeInTheDocument();
    expect(mocks.api.listUsers).toHaveBeenCalled();
    expect(mocks.api.search).not.toHaveBeenCalled();
    expect(screen.getByRole("link", { name: /Users.*access/i })).toHaveAttribute(
      "href",
      "/admin/users",
    );
  });

  it("shows a safe fallback for unknown paths without library or admin calls", async () => {
    window.history.replaceState(null, "", "/s/not-yet-implemented");
    mocks.apiFetch.mockResolvedValue(makeMe("maintainer"));
    render(<App />);

    expect(await screen.findByRole("heading", { name: /Page not found/i })).toBeInTheDocument();
    expect(mocks.api.search).not.toHaveBeenCalled();
    expect(mocks.api.listUsers).not.toHaveBeenCalled();
  });

  it("signs out with a POST and returns to the login screen", async () => {
    mocks.apiFetch.mockImplementation(async (path: string, init?: RequestInit) => {
      if (path === "/api/auth/me") return makeMe("maintainer");
      if (path === "/auth/logout" && init?.method === "POST") return { ok: true };
      throw new Error(`unexpected request ${path}`);
    });
    render(<App />);
    await screen.findByRole("heading", { name: "Film Library" });

    const { default: userEvent } = await import("@testing-library/user-event");
    await userEvent.setup().click(screen.getByRole("button", { name: /Sign out/i }));

    expect(await screen.findByRole("heading", { name: /Sign in to the film library/i })).toBeInTheDocument();
    expect(
      mocks.apiFetch.mock.calls.some(
        ([path, init]) => path === "/auth/logout" && init?.method === "POST",
      ),
    ).toBe(true);
  });
});
