import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "../auth/AuthContext";
import { ApiError } from "../lib/api";
import { LinksPage } from "./LinksPage";
import { capabilitiesFor, makeLinkSummary, makeMe } from "../test/fixtures";

const mocks = vi.hoisted(() => ({
  api: {
    listLinks: vi.fn(),
    disableLink: vi.fn(),
    enableLink: vi.fn(),
  },
  apiFetch: vi.fn(),
}));

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

async function renderLinks(
  role: "maintainer" | "team_member" | "regular_member" = "team_member",
  overrides: Parameters<typeof makeMe>[1] = {},
) {
  mocks.apiFetch.mockImplementation(async (path: string) => {
    if (path === "/api/auth/me") return makeMe(role, overrides);
    throw new Error(`unexpected request ${path}`);
  });
  return render(
    <AuthProvider>
      <LinksPage />
    </AuthProvider>,
  );
}

const activeLink = makeLinkSummary("link-1", {
  title: "Winter Retreat",
  public_url: "/s/token-active",
  item_count: 3,
  status: "active",
  download_enabled: true,
  created_at: "2026-04-12T09:30:00+00:00",
  updated_at: "2026-04-13T10:15:00+00:00",
  created_by: "11111111-1111-1111-1111-111111111111",
  created_by_name: "Tess Team",
  updated_by: "22222222-2222-2222-2222-222222222222",
  updated_by_name: "Lee Leader",
  last_change_note: "Initial share",
  unavailable_item_count: 0,
});
const disabledLink = makeLinkSummary("link-2", {
  title: "Old Camp",
  public_url: "/s/token-disabled",
  item_count: 1,
  status: "disabled",
  download_enabled: false,
  last_change_note: "Paused",
});

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
  mocks.apiFetch.mockReset();
  mocks.api.listLinks.mockResolvedValue({ links: [activeLink, disabledLink] });
});

describe("LinksPage", () => {
  it("renders required link metadata and management controls", async () => {
    await renderLinks("team_member");

    expect(await screen.findByRole("heading", { name: "Shared links" })).toBeInTheDocument();
    expect(await screen.findByText("Winter Retreat")).toBeInTheDocument();
    expect(screen.getByText("/s/token-active")).toBeInTheDocument();
    expect(screen.getByText("3 items")).toBeInTheDocument();
    expect(screen.getByText("Downloads on")).toBeInTheDocument();
    expect(screen.getByText("Downloads off")).toBeInTheDocument();
    expect(screen.getByText("Initial share")).toBeInTheDocument();

    const activeCard = screen.getByRole("article", { name: /Winter Retreat/i });
    expect(within(activeCard).getByText(/Created by Tess Team/i)).toBeInTheDocument();
    expect(within(activeCard).getByText(/Updated by Lee Leader/i)).toBeInTheDocument();
    expect(activeCard.textContent).not.toContain("11111111-1111-1111-1111-111111111111");
    expect(activeCard.textContent).not.toContain("22222222-2222-2222-2222-222222222222");
    expect(within(activeCard).getByRole("link", { name: /Edit Winter Retreat/i })).toHaveAttribute(
      "href",
      "/links/link-1",
    );
    expect(within(activeCard).getByRole("link", { name: /Open Winter Retreat/i })).toHaveAttribute(
      "href",
      "/s/token-active",
    );
    expect(within(activeCard).getByRole("button", { name: /Copy link for Winter Retreat/i })).toBeInTheDocument();
    expect(within(activeCard).getByRole("button", { name: /Disable Winter Retreat/i })).toBeInTheDocument();

    const disabledCard = screen.getByRole("article", { name: /Old Camp/i });
    expect(within(disabledCard).getByRole("button", { name: /Re-enable Old Camp/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "New link" })).toHaveAttribute("href", "/links/new");
  });

  it("copies the public link and disables then re-enables keeping the same URL", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });
    await renderLinks("team_member");
    await screen.findByText("Winter Retreat");
    const activeCard = screen.getByRole("article", { name: /Winter Retreat/i });

    await user.click(within(activeCard).getByRole("button", { name: /Copy link for Winter Retreat/i }));
    const absoluteShareUrl = `${window.location.origin}/s/token-active`;
    expect(writeText).toHaveBeenCalledWith(absoluteShareUrl);
    const copyNotice = await screen.findByText(/Link copied/i);
    expect(copyNotice).toHaveTextContent(absoluteShareUrl);

    mocks.api.listLinks.mockResolvedValueOnce({
      links: [{ ...activeLink, status: "disabled", download_enabled: false }, disabledLink],
    });
    mocks.api.disableLink.mockResolvedValue({ ...activeLink, status: "disabled", download_enabled: false });
    await user.click(within(activeCard).getByRole("button", { name: /Disable Winter Retreat/i }));
    expect(mocks.api.disableLink).toHaveBeenCalledWith("link-1");
    await waitFor(() => expect(mocks.api.listLinks).toHaveBeenCalledTimes(2));
    const disabledCard = await screen.findByRole("article", { name: /Winter Retreat/i });
    expect(within(disabledCard).getByText("/s/token-active")).toBeInTheDocument();
    expect(within(disabledCard).getByRole("button", { name: /Re-enable Winter Retreat/i })).toBeInTheDocument();

    mocks.api.listLinks.mockResolvedValueOnce({ links: [activeLink, disabledLink] });
    mocks.api.enableLink.mockResolvedValue(activeLink);
    await user.click(within(disabledCard).getByRole("button", { name: /Re-enable Winter Retreat/i }));
    expect(mocks.api.enableLink).toHaveBeenCalledWith("link-1");
    await waitFor(() => expect(mocks.api.listLinks).toHaveBeenCalledTimes(3));
    expect(await screen.findByRole("button", { name: /Disable Winter Retreat/i })).toBeInTheDocument();
  });

  it("shows server errors and keeps the current list on failure", async () => {
    mocks.api.disableLink.mockRejectedValue(
      new ApiError("Audience link not found", 404, "link_not_found"),
    );
    const user = userEvent.setup();
    await renderLinks("team_member");
    await screen.findByText("Winter Retreat");

    await user.click(screen.getByRole("button", { name: /Disable Winter Retreat/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Audience link not found");
    expect(screen.getByText("Winter Retreat")).toBeInTheDocument();
    expect(mocks.api.listLinks).toHaveBeenCalledTimes(1);
  });

  it("blocks regular members and makes no management API calls", async () => {
    await renderLinks("regular_member");
    expect(await screen.findByText(/Access restricted/i)).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Shared links" })).toBeNull();
    expect(mocks.api.listLinks).not.toHaveBeenCalled();
  });

  it("blocks even when capability is explicitly false", async () => {
    await renderLinks("team_member", {
      capabilities: { ...capabilitiesFor("team_member"), manage_links: false },
    });
    expect(await screen.findByText(/Access restricted/i)).toBeInTheDocument();
    expect(mocks.api.listLinks).not.toHaveBeenCalled();
  });
  it("shows resolved creator/updater names with safe fallbacks and unavailable hidden counts", async () => {
    const fallbackLink = makeLinkSummary("link-3", {
      title: "Trash after share",
      public_url: "/s/token-trash",
      item_count: 2,
      status: "active",
      download_enabled: true,
      created_by: "33333333-3333-3333-3333-333333333333",
      created_by_name: null,
      updated_by: null,
      updated_by_name: null,
      unavailable_item_count: 1,
      last_change_note: "Item trashed later",
    });
    mocks.api.listLinks.mockResolvedValue({ links: [activeLink, fallbackLink] });
    await renderLinks("team_member");
    const card = await screen.findByRole("article", { name: /Trash after share/i });
    expect(within(card).getByText("2 items")).toBeInTheDocument();
    expect(within(card).getByText(/1 unavailable item hidden/i)).toBeInTheDocument();
    expect(within(card).getByText(/1 linked item is unavailable and hidden/i)).toBeInTheDocument();
    expect(within(card).getByText(/Created by 33333333-3333-3333-3333-333333333333/i)).toBeInTheDocument();
    expect(within(card).getByText(/Updated by unknown/i)).toBeInTheDocument();

    const named = screen.getByRole("article", { name: /Winter Retreat/i });
    expect(within(named).queryByText(/unavailable/i)).toBeNull();
  });

});
