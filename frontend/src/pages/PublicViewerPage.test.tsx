import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../lib/api";
import { PublicViewerPage } from "./PublicViewerPage";
import { makePublicItem } from "../test/fixtures";

const mocks = vi.hoisted(() => ({
  api: {
    getPublicLink: vi.fn(),
    searchPublicLink: vi.fn(),
    getPublicItem: vi.fn(),
    search: vi.fn(),
  },
  apiFetch: vi.fn(),
}));

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

const TOKEN = "tok-public-abc";
const photo = makePublicItem("item-a", "Baptism wide", TOKEN, { events: ["Baptism"] });
const video = makePublicItem("item-b", "Worship set", TOKEN, {
  media_type: "video",
  mime: "video/mp4",
  duration_s: 95,
});

const defaultFacets = {
  people: [],
  speakers: [],
  ministry_groups: [],
  event_tags: [],
};

function publicPage(overrides: Record<string, unknown> = {}) {
  return {
    title: "Winter Retreat",
    download_enabled: true,
    total: 2,
    page: 1,
    per_page: 48,
    has_more: false,
    facets: defaultFacets,
    items: [photo, video],
    ...overrides,
  };
}

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
  mocks.apiFetch.mockReset();
  mocks.api.getPublicLink.mockResolvedValue(publicPage());
});

describe("PublicViewerPage", () => {
  it("shows the gallery with public media URLs and no auth shell", async () => {
    render(<PublicViewerPage token={TOKEN} />);

    expect(await screen.findByRole("heading", { name: "Winter Retreat" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Baptism wide" })).toHaveAttribute(
      "src",
      `/api/public/links/${TOKEN}/items/item-a/thumbnail`,
    );
    expect(screen.getByText("Baptism")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Sign out/i })).toBeNull();
    expect(screen.queryByRole("link", { name: /Library/i })).toBeNull();
    expect(screen.queryByRole("link", { name: /Sign in/i })).toBeNull();
    expect(mocks.apiFetch).not.toHaveBeenCalled();
    expect(mocks.api.getPublicLink).toHaveBeenCalledWith(TOKEN, 1, 48, expect.anything());
  });

  it("public viewer searches only its link and hides downloads when disabled", async () => {
    const hiddenDownload = { ...photo, download_url: null };
    mocks.api.getPublicLink.mockResolvedValue(
      publicPage({ download_enabled: false, items: [hiddenDownload, { ...video, download_url: null }] }),
    );
    const scopedResult = makePublicItem("item-c", "Candlelight prayer", TOKEN, {
      download_url: null,
    });
    mocks.api.searchPublicLink.mockResolvedValue({
      items: [scopedResult],
      total: 1,
      page: 1,
      per_page: 48,
    });
    const user = userEvent.setup();
    render(<PublicViewerPage token={TOKEN} />);

    await screen.findByRole("heading", { name: "Winter Retreat" });
    expect(screen.queryByRole("link", { name: /download/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /download/i })).toBeNull();
    expect(screen.queryByText(/^Download$/i)).toBeNull();

    await user.type(screen.getByLabelText("Search this gallery"), "baptism");
    await user.selectOptions(screen.getByLabelText("Media type"), "photo");
    await user.click(screen.getByRole("button", { name: "Search gallery" }));

    expect(mocks.api.searchPublicLink).toHaveBeenCalledWith(
      TOKEN,
      {
        q: "baptism",
        media_type: "photo",
        page: 1,
        per_page: 48,
      },
      expect.anything(),
    );
    expect(mocks.api.search).not.toHaveBeenCalled();
    expect(mocks.apiFetch).not.toHaveBeenCalled();
    expect(await screen.findByText("Candlelight prayer")).toBeInTheDocument();
    expect(screen.queryByText("Baptism wide")).toBeNull();
    expect(screen.getByRole("status")).toHaveTextContent("1 item in this shared selection");
    expect(screen.queryByRole("link", { name: /download/i })).toBeNull();
  });

  it("shows download controls only when enabled and opens public item detail", async () => {
    mocks.api.getPublicItem.mockResolvedValue({
      ...photo,
      size_bytes: 1200000,
      capture_time_source: "exif",
      created_time: null,
      modified_time: null,
      indexed_at: null,
      annotations: [
        {
          id: "ann-1",
          description: "A quiet baptism beside the font.",
          segment_start_s: 0,
          segment_end_s: 12,
          model: "fake",
          prompt_version: "v1",
          advisory: true,
        },
      ],
      faces: [],
      artifacts: [],
    });
    const user = userEvent.setup();
    render(<PublicViewerPage token={TOKEN} />);
    await screen.findByRole("heading", { name: "Winter Retreat" });

    const download = screen.getByRole("link", { name: "Download Baptism wide" });
    expect(download).toHaveAttribute("href", `/api/public/links/${TOKEN}/items/item-a/download`);

    const open = screen.getByRole("button", { name: "Open Baptism wide" });
    await user.click(open);
    const dialog = await screen.findByRole("dialog", { name: /Baptism wide/i });
    await waitFor(() => expect(mocks.api.getPublicItem).toHaveBeenCalledWith(TOKEN, "item-a", expect.anything()));
    expect(await within(dialog).findByText(/A quiet baptism beside the font/i)).toBeInTheDocument();
    expect(within(dialog).getByRole("link", { name: /Download/i })).toHaveAttribute(
      "href",
      `/api/public/links/${TOKEN}/items/item-a/download`,
    );
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(open).toHaveFocus();
  });

  it("hides detail downloads when the link disables downloads", async () => {
    mocks.api.getPublicLink.mockResolvedValue(
      publicPage({ download_enabled: false, items: [{ ...photo, download_url: null }] }),
    );
    mocks.api.getPublicItem.mockResolvedValue({
      ...photo,
      download_url: null,
      size_bytes: 1,
      capture_time_source: null,
      created_time: null,
      modified_time: null,
      indexed_at: null,
      annotations: [],
      faces: [],
      artifacts: [],
    });
    const user = userEvent.setup();
    render(<PublicViewerPage token={TOKEN} />);
    await screen.findByRole("heading", { name: "Winter Retreat" });
    await user.click(screen.getByRole("button", { name: "Open Baptism wide" }));
    const dialog = await screen.findByRole("dialog", { name: /Baptism wide/i });
    expect(within(dialog).queryByRole("link", { name: /download/i })).toBeNull();
  });

  it("renders video proxy stream in detail via public stream URL", async () => {
    mocks.api.getPublicLink.mockResolvedValue(
      publicPage({ total: 1, items: [video] }),
    );
    mocks.api.getPublicItem.mockResolvedValue({
      ...video,
      size_bytes: 3,
      capture_time_source: null,
      created_time: null,
      modified_time: null,
      indexed_at: null,
      annotations: [],
      faces: [],
      artifacts: [],
    });
    const user = userEvent.setup();
    render(<PublicViewerPage token={TOKEN} />);
    await screen.findByRole("heading", { name: "Winter Retreat" });
    await user.click(screen.getByRole("button", { name: "Open Worship set" }));
    const dialog = await screen.findByRole("dialog", { name: /Worship set/i });
    const player = await within(dialog).findByLabelText("Video: Worship set");
    expect(player).toHaveAttribute("src", `/api/public/links/${TOKEN}/items/item-b/stream`);
  });

  it("shows a clean unavailable state for invalid, unknown or disabled links without leaking the token", async () => {
    mocks.api.getPublicLink.mockRejectedValue(
      new ApiError("The requested item was not found.", 404, "link_unavailable"),
    );
    render(<PublicViewerPage token={TOKEN} />);

    expect(await screen.findByRole("heading", { name: "This gallery is unavailable" })).toBeInTheDocument();
    expect(screen.getByText(/invalid, disabled, or no longer shared/i)).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(TOKEN);
    expect(screen.queryByRole("link", { name: /download/i })).toBeNull();
    expect(screen.queryByText(/Sign in/i)).toBeNull();
  });

  it("shows a retry state for transient load errors", async () => {
    mocks.api.getPublicLink
      .mockRejectedValueOnce(new ApiError("Server unavailable", 502, "invalid_response"))
      .mockResolvedValueOnce(publicPage());
    const user = userEvent.setup();
    render(<PublicViewerPage token={TOKEN} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Server unavailable");
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { name: "Winter Retreat" })).toBeInTheDocument();
  });
  it("renders safe facet filters and forwards every public search field", async () => {
    mocks.api.getPublicLink.mockResolvedValue(
      publicPage({
        facets: {
          people: [{ id: "person-1", name: "Alice Tan", label: "Alice Tan" }],
          speakers: [{ id: "speaker-1", name: "Pastor Chan", label: "Pastor Chan" }],
          ministry_groups: [{ id: "group-1", name: "Worship", label: "Worship" }],
          event_tags: ["Baptism", "Winter Retreat"],
        },
      }),
    );
    mocks.api.searchPublicLink.mockResolvedValue({
      items: [photo],
      total: 1,
      page: 1,
      per_page: 48,
      has_more: false,
    });
    const user = userEvent.setup();
    render(<PublicViewerPage token={TOKEN} />);
    await screen.findByRole("heading", { name: "Winter Retreat" });

    await user.type(screen.getByLabelText("Search this gallery"), "grace");
    await user.selectOptions(screen.getByLabelText("Person"), "person-1");
    await user.selectOptions(screen.getByLabelText("Speaker"), "speaker-1");
    await user.selectOptions(screen.getByLabelText("Ministry group"), "group-1");
    await user.click(screen.getByLabelText("Baptism"));
    await user.click(screen.getByLabelText("Winter Retreat"));
    await user.selectOptions(screen.getByLabelText("Media type"), "video");
    await user.click(screen.getByRole("button", { name: "Search gallery" }));

    expect(mocks.api.searchPublicLink).toHaveBeenCalledWith(
      TOKEN,
      {
        q: "grace",
        person_ids: ["person-1"],
        speaker_ids: ["speaker-1"],
        ministry_group_ids: ["group-1"],
        event_tags: ["Baptism", "Winter Retreat"],
        media_type: "video",
        page: 1,
        per_page: 48,
      },
      expect.anything(),
    );
    expect(mocks.api.search).not.toHaveBeenCalled();
    expect(mocks.apiFetch).not.toHaveBeenCalled();
    expect(document.body.textContent).not.toContain(TOKEN);
    expect(screen.queryByRole("button", { name: /Sign out/i })).toBeNull();
    expect(screen.queryByRole("link", { name: /Sign in/i })).toBeNull();
    expect(screen.queryByRole("link", { name: /^Library$/i })).toBeNull();
    expect(await screen.findByText("Baptism wide")).toBeInTheDocument();
  });

  it("loads more public gallery pages instead of silently truncating at 48", async () => {
    const secondPhoto = makePublicItem("item-c", "Second page photo", TOKEN);
    mocks.api.getPublicLink
      .mockResolvedValueOnce(
        publicPage({ total: 60, has_more: true, items: [photo, video] }),
      )
      .mockResolvedValueOnce(
        publicPage({
          total: 60,
          page: 2,
          has_more: false,
          items: [secondPhoto],
        }),
      );
    const user = userEvent.setup();
    render(<PublicViewerPage token={TOKEN} />);
    await screen.findByRole("heading", { name: "Winter Retreat" });
    await screen.findByText("Baptism wide");

    await user.click(screen.getByRole("button", { name: "Load more" }));
    await waitFor(() =>
      expect(mocks.api.getPublicLink).toHaveBeenLastCalledWith(
        TOKEN,
        2,
        48,
        expect.anything(),
      ),
    );
    expect(await screen.findByText("Second page photo")).toBeInTheDocument();
    expect(screen.getByText("Baptism wide")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Load more" })).toBeNull();
  });

  it("loads more public search results with applied filters and pagination", async () => {
    const nextPageItem = makePublicItem("item-d", "Second search page", TOKEN);
    mocks.api.searchPublicLink
      .mockResolvedValueOnce({
        items: [photo],
        total: 60,
        page: 1,
        per_page: 48,
        has_more: true,
      })
      .mockResolvedValueOnce({
        items: [nextPageItem],
        total: 60,
        page: 2,
        per_page: 48,
        has_more: false,
      });
    const user = userEvent.setup();
    render(<PublicViewerPage token={TOKEN} />);
    await screen.findByRole("heading", { name: "Winter Retreat" });
    await screen.findByText("Baptism wide");

    await user.type(screen.getByLabelText("Search this gallery"), "baptism");
    await user.click(screen.getByRole("button", { name: "Search gallery" }));
    await waitFor(() =>
      expect(mocks.api.searchPublicLink).toHaveBeenCalledTimes(1),
    );
    expect(mocks.api.searchPublicLink).toHaveBeenLastCalledWith(
      TOKEN,
      { q: "baptism", page: 1, per_page: 48 },
      expect.anything(),
    );
    await user.click(await screen.findByRole("button", { name: "Load more" }));
    await waitFor(() =>
      expect(mocks.api.searchPublicLink).toHaveBeenCalledTimes(2),
    );
    expect(mocks.api.searchPublicLink).toHaveBeenLastCalledWith(
      TOKEN,
      { q: "baptism", page: 2, per_page: 48 },
      expect.anything(),
    );
    expect(await screen.findByText("Second search page")).toBeInTheDocument();
    expect(screen.getByText("Baptism wide")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Load more" })).toBeNull();
  });

});
