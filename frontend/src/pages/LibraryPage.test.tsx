import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "../auth/AuthContext";
import { LibraryPage } from "./LibraryPage";
import { capabilitiesFor, makeDetail, makeEntity, makeItem, makeMe } from "../test/fixtures";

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
    createLink: vi.fn(),
  },
  apiFetch: vi.fn(),
}));

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

const itemA = makeItem("item-a", "Item A", { events: ["Baptism"] });
const itemB = makeItem("item-b", "Item B", {
  media_type: "video",
  mime: "video/mp4",
  events: ["Baptism"],
});

async function renderLibrary(
  role: "maintainer" | "leader" | "regular_member" = "maintainer",
  overrides: Parameters<typeof makeMe>[1] = {},
) {
  mocks.apiFetch.mockImplementation(async (path: string) => {
    if (path === "/api/auth/me") return makeMe(role, overrides);
    throw new Error(`unexpected request ${path}`);
  });
  const utils = render(
    <AuthProvider>
      <LibraryPage />
    </AuthProvider>,
  );
  await screen.findByRole("heading", { name: "Film Library" });
  return utils;
}

beforeEach(() => {
  mocks.api.search.mockReset();
  mocks.api.getItem.mockReset();
  mocks.api.listEntities.mockReset();
  mocks.api.listTags.mockReset();
  mocks.api.bulkTags.mockReset();
  mocks.api.createLink.mockReset();
  mocks.apiFetch.mockReset();

  mocks.api.listEntities.mockImplementation(async (kind: string) => {
    if (kind === "person") return { entities: [makeEntity("person-1", "person", "Alice Tan")] };
    if (kind === "speaker") return { entities: [makeEntity("speaker-1", "speaker", "Pastor Bob")] };
    if (kind === "ministry_group") {
      return { entities: [makeEntity("group-1", "ministry_group", "Worship Team")] };
    }
    return { entities: [] };
  });
  mocks.api.listTags.mockResolvedValue({
    tags: [{ kind: "event", label: "Baptism", entity_id: null, item_count: 2 }],
  });
});

describe("LibraryPage", () => {
  it("shows search results and bulk-tags a selection without creating a link", async () => {
    mocks.api.search.mockResolvedValue({
      items: [itemA, itemB],
      total: 2,
      page: 1,
      per_page: 24,
    });
    mocks.api.bulkTags.mockResolvedValue({
      change_event_id: "event-1",
      item_ids: [itemA.id, itemB.id],
      created: [{ kind: "action", label: "baptism" }],
      added: [{ kind: "action", label: "baptism" }],
      removed: [],
      tags: {},
    });

    const user = userEvent.setup();
    await renderLibrary();
    await screen.findByText("Item A");

    await user.click(screen.getByLabelText("Select Item A"));
    await user.click(screen.getByLabelText("Select Item B"));
    await user.type(screen.getByPlaceholderText("Tag value"), "baptism");
    await user.click(screen.getByRole("button", { name: "Apply tags" }));

    expect(mocks.api.bulkTags).toHaveBeenCalledWith({
      item_ids: [itemA.id, itemB.id],
      add: [{ kind: "action", label: "baptism" }],
      remove: [],
    });
    expect(mocks.api.createLink).not.toHaveBeenCalled();
    expect(
      mocks.apiFetch.mock.calls.some(([path]) => String(path).includes("link")),
    ).toBe(false);
    expect(await screen.findByText(/Tag added to 2 items/i)).toBeInTheDocument();

    await user.click(screen.getByLabelText("Select Item B"));
    expect(screen.queryByText(/Tag added to 2 items/i)).toBeNull();
  });

  it("refreshes after bulk tagging with the applied query and filters, not live drafts", async () => {
    mocks.api.search.mockResolvedValue({
      items: [itemA, itemB],
      total: 2,
      page: 1,
      per_page: 24,
    });
    mocks.api.bulkTags.mockResolvedValue({
      change_event_id: "event-draft",
      item_ids: [itemA.id],
      created: [{ kind: "action", label: "baptism" }],
      added: [{ kind: "action", label: "baptism" }],
      removed: [],
      tags: {},
    });

    const user = userEvent.setup();
    await renderLibrary();
    await screen.findByText("Item A");
    expect(mocks.api.search).toHaveBeenLastCalledWith({ page: 1, per_page: 24 });

    // Draft edits that were never submitted via Search / Apply filters.
    await user.type(screen.getByLabelText("Search library"), "unsubmitted draft");
    await user.selectOptions(screen.getByLabelText("Person"), "person-1");
    await user.selectOptions(screen.getByLabelText("Media type"), "video");

    await user.click(screen.getByLabelText("Select Item A"));
    await user.type(screen.getByPlaceholderText("Tag value"), "baptism");
    await user.click(screen.getByRole("button", { name: "Apply tags" }));

    await waitFor(() =>
      expect(mocks.api.search).toHaveBeenLastCalledWith({ page: 1, per_page: 24 }),
    );
    expect(mocks.api.search).toHaveBeenCalledTimes(2);
  });

  it("renders bulk-tag errors and leaves the input available", async () => {
    mocks.api.search.mockResolvedValue({
      items: [itemA],
      total: 1,
      page: 1,
      per_page: 24,
    });
    mocks.api.bulkTags.mockRejectedValue(new Error("Tag value is not allowed"));

    const user = userEvent.setup();
    await renderLibrary();
    await screen.findByText("Item A");
    await user.click(screen.getByLabelText("Select Item A"));
    await user.type(screen.getByPlaceholderText("Tag value"), "bad");
    await user.click(screen.getByRole("button", { name: "Apply tags" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Tag value is not allowed");
    expect(screen.getByPlaceholderText("Tag value")).toBeEnabled();
  });

  it("lets regular members with library edit capability bulk tag", async () => {
    mocks.api.search.mockResolvedValue({
      items: [itemA],
      total: 1,
      page: 1,
      per_page: 24,
    });
    mocks.api.bulkTags.mockResolvedValue({
      change_event_id: "event-regular",
      item_ids: [itemA.id],
      created: [{ kind: "action", label: "baptism" }],
      added: [{ kind: "action", label: "baptism" }],
      removed: [],
      tags: {},
    });

    const user = userEvent.setup();
    await renderLibrary("regular_member");
    await screen.findByText("Item A");
    await user.click(screen.getByLabelText("Select Item A"));
    await user.type(screen.getByPlaceholderText("Tag value"), "baptism");
    await user.click(screen.getByRole("button", { name: "Apply tags" }));

    expect(mocks.api.bulkTags).toHaveBeenCalledWith({
      item_ids: [itemA.id],
      add: [{ kind: "action", label: "baptism" }],
      remove: [],
    });
  });

  it("hides selection and bulk tagging without edit_library capability", async () => {
    mocks.api.search.mockResolvedValue({
      items: [itemA],
      total: 1,
      page: 1,
      per_page: 24,
    });
    await renderLibrary("regular_member", {
      capabilities: { ...capabilitiesFor("regular_member"), edit_library: false },
    });
    await screen.findByText("Item A");
    expect(screen.queryByLabelText("Select Item A")).toBeNull();
    expect(screen.queryByRole("button", { name: "Apply tags" })).toBeNull();
  });

  it("supports remove semantics and entity tags from confirmed entities", async () => {
    mocks.api.search.mockResolvedValue({
      items: [itemA],
      total: 1,
      page: 1,
      per_page: 24,
    });
    mocks.api.bulkTags.mockResolvedValue({
      change_event_id: "event-2",
      item_ids: [itemA.id],
      created: [],
      added: [],
      removed: [{ kind: "person", label: "Alice Tan" }],
      tags: {},
    });

    const user = userEvent.setup();
    await renderLibrary();
    await screen.findByText("Item A");
    await user.click(screen.getByLabelText("Select Item A"));

    await user.click(screen.getByRole("button", { name: "Remove" }));
    await user.selectOptions(screen.getByLabelText("Tag kind"), "person");
    await user.selectOptions(screen.getByLabelText(/Confirmed person/i), "person-1");
    await user.click(screen.getByRole("button", { name: "Apply tags" }));

    expect(mocks.api.bulkTags).toHaveBeenCalledWith({
      item_ids: [itemA.id],
      add: [],
      remove: [{ kind: "person", entity_id: "person-1" }],
    });
  });

  it("renders the video proxy, advisory auto annotation and manual tags in the viewer", async () => {
    const videoItem = makeItem("video-1", "Easter Vigil", {
      media_type: "video",
      mime: "video/mp4",
      duration_s: 95,
      events: ["Easter"],
    });
    const detail = makeDetail("video-1", "Easter Vigil", {
      media_type: "video",
      mime: "video/mp4",
      duration_s: 95,
      stream_url: "/api/items/video-1/stream",
      download_url: "/api/items/video-1/download",
      tags: [
        { kind: "event", label: "Easter" },
        { kind: "action", label: "baptism" },
        { kind: "person", label: "Alice Tan" },
      ],
      people: ["Alice Tan"],
      annotations: [
        {
          id: "ann-1",
          description: "A quiet baptism scene beside the candlelit font.",
          segment_start_s: 0,
          segment_end_s: 12,
          model: "caption-v1",
          prompt_version: "1",
          advisory: true,
        },
      ],
      faces: [
        {
          id: "face-1",
          frame_time_s: 2,
          bbox: [0, 0, 1, 1],
          det_score: 0.9,
          model: "face-v1",
          cluster_status: "candidate",
          confirmed_person: null,
        },
      ],
    });
    mocks.api.search.mockResolvedValue({
      items: [videoItem],
      total: 1,
      page: 1,
      per_page: 24,
    });
    mocks.api.getItem.mockResolvedValue(detail);

    const user = userEvent.setup();
    await renderLibrary();
    await screen.findByText("Easter Vigil");
    await user.click(screen.getByRole("button", { name: "Easter Vigil" }));

    const dialog = await screen.findByRole("dialog", { name: /Easter Vigil/i });
    const video = dialog.querySelector("video");
    expect(video).not.toBeNull();
    expect(video).toHaveAttribute("controls");
    expect(video).toHaveAttribute("src", "/api/items/video-1/stream");

    expect(within(dialog).getByText("Advisory — auto-generated")).toBeInTheDocument();
    expect(
      within(dialog).getByRole("heading", { name: "Auto-generated description" }),
    ).toBeInTheDocument();
    expect(
      within(dialog).getByText("A quiet baptism scene beside the candlelit font."),
    ).toBeInTheDocument();
    expect(within(dialog).getByText("baptism")).toBeInTheDocument();
    expect(within(dialog).getAllByText("Alice Tan").length).toBeGreaterThan(0);
    expect(within(dialog).getByRole("link", { name: /Open in Google Drive/i })).toHaveAttribute(
      "href",
      detail.drive_url,
    );
    expect(within(dialog).getByRole("link", { name: /^Download$/i })).toHaveAttribute(
      "href",
      "/api/items/video-1/download",
    );
    expect(dialog.textContent).not.toMatch(/candidate/i);

    expect(within(dialog).getByRole("button", { name: "Close viewer" })).toHaveFocus();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByRole("button", { name: "Easter Vigil" })).toHaveFocus();
  });

  it("filters search with confirmed entities and clear filters resets them", async () => {
    mocks.api.search.mockResolvedValue({
      items: [itemA],
      total: 1,
      page: 1,
      per_page: 24,
    });

    const user = userEvent.setup();
    await renderLibrary();
    await screen.findByText("Item A");

    expect(screen.getByRole("option", { name: "Alice Tan" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Pastor Bob" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Worship Team" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Baptism" })).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Person"), "person-1");
    await user.selectOptions(screen.getByLabelText("Media type"), "photo");
    await user.click(screen.getByRole("button", { name: "Apply filters" }));

    expect(mocks.api.search).toHaveBeenLastCalledWith(
      expect.objectContaining({
        person_ids: ["person-1"],
        media_type: "photo",
        page: 1,
      }),
    );

    await user.click(screen.getByRole("button", { name: "Clear filters" }));
    await user.click(screen.getByRole("button", { name: "Apply filters" }));
    const lastPayload = mocks.api.search.mock.calls.at(-1)?.[0];
    expect(lastPayload.person_ids).toBeUndefined();
    expect(lastPayload.media_type).toBeUndefined();
  });

  it("shows an error state when search fails and keeps controls usable", async () => {
    mocks.api.search.mockRejectedValue(new Error("Search is unavailable right now"));
    await renderLibrary();
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Search is unavailable right now",
    );
    expect(screen.getByRole("button", { name: "Search" })).toBeEnabled();
  });
});
