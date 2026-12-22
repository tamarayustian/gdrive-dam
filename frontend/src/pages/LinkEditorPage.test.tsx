import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "../auth/AuthContext";
import { ApiError } from "../lib/api";
import { LinkEditorPage } from "./LinkEditorPage";
import { makeItem, makeLinkDetail, makeMe } from "../test/fixtures";

const mocks = vi.hoisted(() => ({
  api: {
    search: vi.fn(),
    getLink: vi.fn(),
    createLink: vi.fn(),
    updateLink: vi.fn(),
    replaceLinkSelection: vi.fn(),
    disableLink: vi.fn(),
    enableLink: vi.fn(),
    listLinks: vi.fn(),
  },
  apiFetch: vi.fn(),
}));

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

async function renderEditor(linkId?: string, role: "team_member" | "regular_member" = "team_member") {
  mocks.apiFetch.mockImplementation(async (path: string) => {
    if (path === "/api/auth/me") return makeMe(role);
    throw new Error(`unexpected request ${path}`);
  });
  return render(
    <AuthProvider>
      <LinkEditorPage linkId={linkId} />
    </AuthProvider>,
  );
}

const itemA = makeItem("item-a", "Item A");
const itemB = makeItem("item-b", "Item B");
const itemC = makeItem("item-c", "Item C");
const detail = makeLinkDetail("link-1", {
  title: "Old title",
  public_url: "/s/token-keep",
  item_count: 1,
  download_enabled: true,
  last_change_note: "Initial",
  created_by: "44444444-4444-4444-4444-444444444444",
  created_by_name: "Mara Maintainer",
  updated_by: "55555555-5555-5555-5555-555555555555",
  updated_by_name: "Lee Leader",
  unavailable_item_count: 0,
});

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
  mocks.apiFetch.mockReset();
  mocks.api.search.mockResolvedValue({ items: [itemA, itemB, itemC], total: 3, page: 1, per_page: 24 });
  mocks.api.getLink.mockResolvedValue(detail);
});

describe("LinkEditorPage", () => {
  it("creates a link with initial selection, title and download toggle", async () => {
    const created = makeLinkDetail("link-new", {
      title: "Youth Camp",
      public_url: "/s/token-new",
      item_count: 2,
      download_enabled: true,
    });
    mocks.api.createLink.mockResolvedValue(created);
    mocks.api.updateLink.mockResolvedValue({ ...created, download_enabled: false });
    const user = userEvent.setup();
    await renderEditor();
    await screen.findByRole("heading", { name: "Create audience link" });

    await user.type(screen.getByLabelText("Title"), "Youth Camp");
    await user.type(screen.getByLabelText("Change note (optional)"), "shared with parents");
    await user.click(await screen.findByLabelText("Select Item A"));
    await user.click(screen.getByLabelText("Select Item C"));
    await user.click(screen.getByLabelText("Allow downloads"));
    expect(screen.getByLabelText("Allow downloads")).not.toBeChecked();

    await user.click(screen.getByRole("button", { name: "Create link" }));

    await waitFor(() =>
      expect(mocks.api.createLink).toHaveBeenCalledWith({
        title: "Youth Camp",
        item_ids: ["item-a", "item-c"],
        note: "shared with parents",
      }),
    );
    await waitFor(() =>
      expect(mocks.api.updateLink).toHaveBeenCalledWith("link-new", { download_enabled: false }),
    );
    expect(window.location.pathname).toBe("/links/link-new");
  });

  it("persists the created link id and retries download toggle without duplicating the link", async () => {
    const created = makeLinkDetail("link-retry", {
      title: "Retry link",
      public_url: "/s/token-retry",
      item_count: 1,
      download_enabled: true,
    });
    mocks.api.createLink.mockResolvedValue(created);
    mocks.api.updateLink.mockRejectedValueOnce(
      new ApiError("Temporary service failure", 503, "http_503"),
    );
    const user = userEvent.setup();
    await renderEditor();
    await screen.findByRole("heading", { name: "Create audience link" });

    await user.type(screen.getByLabelText("Title"), "Retry link");
    await user.click(await screen.findByLabelText("Select Item A"));
    await user.click(screen.getByLabelText("Allow downloads"));
    await user.click(screen.getByRole("button", { name: "Create link" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/The link was created/i);
    expect(alert).toHaveTextContent(/Temporary service failure/i);
    expect(mocks.api.createLink).toHaveBeenCalledTimes(1);
    expect(mocks.api.updateLink).toHaveBeenCalledWith("link-retry", { download_enabled: false });
    expect(window.location.pathname).not.toBe("/links/link-retry");
    expect(await screen.findByRole("heading", { name: "Edit audience link" })).toBeInTheDocument();
    expect(await screen.findByText("/s/token-retry")).toBeInTheDocument();
    expect(screen.getByText("Active — visitors can open this public gallery.")).toBeInTheDocument();
    expect(screen.getByLabelText("Allow downloads")).toBeChecked();
    expect(screen.queryByRole("button", { name: "Create link" })).toBeNull();

    mocks.api.updateLink.mockResolvedValueOnce({ ...created, download_enabled: false });
    await user.click(screen.getByRole("button", { name: "Retry disabling downloads" }));

    await waitFor(() =>
      expect(mocks.api.updateLink).toHaveBeenLastCalledWith("link-retry", {
        download_enabled: false,
      }),
    );
    await waitFor(() => expect(window.location.pathname).toBe("/links/link-retry"));
    expect(mocks.api.createLink).toHaveBeenCalledTimes(1);
    expect(mocks.api.updateLink).toHaveBeenCalledTimes(2);
  });

  it("copies the absolute public URL built from the current origin", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });
    await renderEditor("link-1");
    await screen.findByLabelText("Title");

    await user.click(screen.getByRole("button", { name: "Copy public link" }));
    const absoluteShareUrl = `${window.location.origin}/s/token-keep`;
    expect(writeText).toHaveBeenCalledWith(absoluteShareUrl);
    expect(await screen.findByText(/Public link copied/i)).toHaveTextContent(absoluteShareUrl);
  });

  it("loads an existing snapshot, searches library items and replaces selection deliberately", async () => {
    mocks.api.replaceLinkSelection.mockResolvedValue({
      ...detail,
      item_count: 1,
      items: [
        {
          id: "item-b",
          name: "Item B",
          mime: "image/jpeg",
          media_type: "photo",
          status: "ready",
          capture_time: "2026-04-12T09:30:00+00:00",
        },
      ],
    });
    const user = userEvent.setup();
    await renderEditor("link-1");
    await screen.findByRole("heading", { name: "Edit audience link" });

    const snapshot = await screen.findByRole("region", { name: "Snapshot items" });
    expect(within(snapshot).getByText("Item A")).toBeInTheDocument();
    expect(within(snapshot).queryByText("Item B")).toBeNull();

    await user.type(screen.getByLabelText("Search library items"), "camp");
    await user.click(screen.getByRole("button", { name: "Search items" }));
    expect(mocks.api.search).toHaveBeenLastCalledWith({ q: "camp", page: 1, per_page: 24 });

    const picker = screen.getByRole("region", { name: "Library items" });
    expect(within(picker).getByLabelText("Select Item A")).toBeChecked();
    expect(within(picker).getByLabelText("Select Item B")).not.toBeChecked();

    await user.click(within(snapshot).getByRole("button", { name: "Remove Item A" }));
    await user.click(within(picker).getByLabelText("Select Item B"));
    await user.click(screen.getByRole("button", { name: "Save snapshot" }));

    await waitFor(() =>
      expect(mocks.api.replaceLinkSelection).toHaveBeenCalledWith("link-1", {
        item_ids: ["item-b"],
      }),
    );
    expect(await screen.findByText(/Snapshot saved/i)).toBeInTheDocument();
    expect(screen.getByText("/s/token-keep")).toBeInTheDocument();
  });

  it("renames, toggles download, disables and re-enables with the same public URL", async () => {
    mocks.api.updateLink.mockImplementation(async (_id: string, payload: Record<string, unknown>) => ({
      ...detail,
      title: (payload.title as string) ?? detail.title,
      download_enabled: (payload.download_enabled as boolean) ?? detail.download_enabled,
      last_change_note: (payload.note as string) ?? detail.last_change_note,
    }));
    mocks.api.disableLink.mockResolvedValue({ ...detail, status: "disabled", download_enabled: false });
    mocks.api.enableLink.mockResolvedValue({ ...detail, status: "active", download_enabled: false });
    const user = userEvent.setup();
    await renderEditor("link-1");
    await screen.findByRole("heading", { name: "Edit audience link" });

    const title = await screen.findByLabelText("Title");
    await user.clear(title);
    await user.type(title, "New title");
    await user.click(screen.getByLabelText("Allow downloads"));
    const note = screen.getByLabelText("Change note (optional)");
    await user.clear(note);
    await user.type(note, "tightened");
    await user.click(screen.getByRole("button", { name: "Save details" }));

    expect(mocks.api.updateLink).toHaveBeenCalledWith("link-1", {
      title: "New title",
      download_enabled: false,
      note: "tightened",
    });
    expect(await screen.findByText(/Details saved/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Disable link" }));
    expect(mocks.api.disableLink).toHaveBeenCalledWith("link-1");
    expect(await screen.findByRole("button", { name: "Re-enable link" })).toBeInTheDocument();
    expect(screen.getByText("/s/token-keep")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Re-enable link" }));
    expect(mocks.api.enableLink).toHaveBeenCalledWith("link-1");
    expect(await screen.findByRole("button", { name: "Disable link" })).toBeInTheDocument();
    expect(screen.getByText("/s/token-keep")).toBeInTheDocument();
  });

  it("shows errors clearly and preserves selection and title on failed changes", async () => {
    mocks.api.updateLink.mockRejectedValue(
      new ApiError("title must not be empty", 422, "invalid_link"),
    );
    mocks.api.replaceLinkSelection.mockRejectedValue(
      new ApiError("Item is not ready: item-b", 409, "item_not_ready"),
    );
    const user = userEvent.setup();
    await renderEditor("link-1");
    await screen.findByRole("heading", { name: "Edit audience link" });

    const title = await screen.findByLabelText("Title");
    await user.clear(title);
    await user.type(title, "Draft title");
    await user.click(screen.getByRole("button", { name: "Save details" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("title must not be empty");
    expect(title).toHaveValue("Draft title");

    await user.click(screen.getByLabelText("Select Item B"));
    await user.click(screen.getByRole("button", { name: "Save snapshot" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Item is not ready: item-b");
    const snapshot = screen.getByRole("region", { name: "Snapshot items" });
    expect(within(snapshot).getByText("Item A")).toBeInTheDocument();
    expect(within(snapshot).getByText("Item B")).toBeInTheDocument();
  });

  it("surfaces load errors and denies users without manage_links", async () => {
    mocks.api.getLink.mockRejectedValueOnce(
      new ApiError("Audience link not found", 404, "link_not_found"),
    );
    const first = await renderEditor("missing-link");
    expect(await screen.findByRole("alert")).toHaveTextContent("Audience link not found");
    first.unmount();

    const blocked = await renderEditor("link-1", "regular_member");
    expect(await screen.findByText(/Access restricted/i)).toBeInTheDocument();
    expect(blocked.queryByText("Old title")).toBeNull();
  });

  it("keeps invalid forms from calling the API", async () => {
    const user = userEvent.setup();
    await renderEditor();
    await screen.findByRole("heading", { name: "Create audience link" });
    await user.click(screen.getByRole("button", { name: "Create link" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Enter a link title/i);
    expect(mocks.api.createLink).not.toHaveBeenCalled();

    await user.type(screen.getByLabelText("Title"), "No items");
    await user.click(screen.getByRole("button", { name: "Create link" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Select at least one library item/i);
    expect(mocks.api.createLink).not.toHaveBeenCalled();
  });
  it("shows resolved audit names and hides unavailable snapshot rows with a replacement note", async () => {
    const detailWithHidden = makeLinkDetail("link-trash", {
      title: "Trash after link",
      public_url: "/s/token-trash-edit",
      item_count: 1,
      unavailable_item_count: 2,
      created_by: "66666666-6666-6666-6666-666666666666",
      created_by_name: "Maya Maker",
      updated_by: "77777777-7777-7777-7777-777777777777",
      updated_by_name: "Tess Team",
      items: [
        {
          id: "item-a",
          name: "Item A",
          mime: "image/jpeg",
          media_type: "photo",
          status: "ready",
          capture_time: "2026-04-12T09:30:00+00:00",
        },
      ],
    });
    mocks.api.getLink.mockResolvedValue(detailWithHidden);
    mocks.api.replaceLinkSelection.mockResolvedValue({ ...detailWithHidden, unavailable_item_count: 0 });
    const user = userEvent.setup();
    await renderEditor("link-trash");
    await screen.findByRole("heading", { name: "Edit audience link" });
    await screen.findByText("/s/token-trash-edit");

    expect(await screen.findByText(/Created by Maya Maker/i)).toBeInTheDocument();
    expect(screen.getByText(/Updated by Tess Team/i)).toBeInTheDocument();
    expect(document.body.textContent).not.toContain("66666666-6666-6666-6666-666666666666");
    expect(document.body.textContent).not.toContain("77777777-7777-7777-7777-777777777777");

    const snapshot = await screen.findByRole("region", { name: "Snapshot items" });
    expect(within(snapshot).getByText("Item A")).toBeInTheDocument();
    expect(within(snapshot).getByText(/2 linked snapshot items are unavailable/i)).toBeInTheDocument();
    expect(within(snapshot).getByText(/Saving the snapshot replaces the selection with the ready items/i)).toBeInTheDocument();
    expect(within(snapshot).queryByText(/Item B/i)).toBeNull();
    expect(within(snapshot).getAllByRole("listitem")).toHaveLength(1);

    const picker = screen.getByRole("region", { name: "Library items" });
    await user.click(await within(picker).findByLabelText("Select Item B"));
    await user.click(screen.getByRole("button", { name: "Save snapshot" }));
    await waitFor(() =>
      expect(mocks.api.replaceLinkSelection).toHaveBeenCalledWith("link-trash", {
        item_ids: ["item-a", "item-b"],
      }),
    );
    expect(mocks.api.createLink).not.toHaveBeenCalled();
  });

});
