import { StrictMode } from "react";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "../auth/AuthContext";
import { ApiError } from "../lib/api";
import { PeoplePage } from "./PeoplePage";
import { capabilitiesFor, makeEntity, makeFaceCluster, makeMe } from "../test/fixtures";

const mocks = vi.hoisted(() => ({
  api: {
    listFaceClusters: vi.fn(),
    listEntities: vi.fn(),
    confirmCluster: vi.fn(),
    assignCluster: vi.fn(),
    ignoreCluster: vi.fn(),
    splitCluster: vi.fn(),
    renameEntity: vi.fn(),
    mergeEntities: vi.fn(),
    listLinks: vi.fn(),
  },
  apiFetch: vi.fn(),
}));

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

async function renderPeople(
  role: "maintainer" | "team_member" | "regular_member" = "regular_member",
  overrides: Parameters<typeof makeMe>[1] = {},
) {
  mocks.apiFetch.mockImplementation(async (path: string) => {
    if (path === "/api/auth/me") return makeMe(role, overrides);
    throw new Error(`unexpected request ${path}`);
  });
  return render(
    <AuthProvider>
      <PeoplePage />
    </AuthProvider>,
  );
}

const candidate = makeFaceCluster("cluster-1");
const alice = makeEntity("person-1", "person", "Alice Tan");
const bob = makeEntity("person-2", "person", "Bob Chan");

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
  mocks.apiFetch.mockReset();
  mocks.api.listFaceClusters.mockResolvedValue({ clusters: [candidate] });
  mocks.api.listEntities.mockResolvedValue({ entities: [alice, bob] });
});

describe("PeoplePage", () => {
  it("regular member sees People mapping actions but no link-management actions", async () => {
    await renderPeople("regular_member");

    expect(await screen.findByRole("heading", { name: "People" })).toBeInTheDocument();
    expect(await screen.findByText("Unnamed face cluster 1")).toBeInTheDocument();
    const confirmed = screen.getByRole("region", { name: "Confirmed people" });
    expect(within(confirmed).getByText("Alice Tan")).toBeInTheDocument();

    const clusterCard = screen.getByRole("article", { name: /Unnamed face cluster 1/i });
    expect(within(clusterCard).getByRole("button", { name: "Confirm as new person" })).toBeEnabled();
    expect(within(clusterCard).getByRole("button", { name: "Ignore cluster" })).toBeEnabled();
    expect(within(clusterCard).getByLabelText(/Assign unnamed cluster to existing person/i)).toBeInTheDocument();

    expect(screen.queryByRole("link", { name: /Links/i })).toBeNull();
    expect(screen.queryByRole("link", { name: /Shared links/i })).toBeNull();
    expect(mocks.api.listLinks).not.toHaveBeenCalled();
    expect(screen.queryByText(/Create audience link/i)).toBeNull();
  });

  it("renders candidate clusters as unnamed evidence distinct from confirmed people", async () => {
    await renderPeople();

    expect(await screen.findByText("Unnamed face cluster 1")).toBeInTheDocument();
    expect(screen.queryByText(/candidate name/i)).toBeNull();
    const img = screen.getByRole("img", { name: /Item poster with face evidence from item item-a/i });
    expect(img).toHaveAttribute("src", "/api/items/item-a/thumbnail");
    expect(screen.getByText(/Frame at 0:04/i)).toBeInTheDocument();
    expect(screen.getByText(/Detection 0.95/i)).toBeInTheDocument();
    const bboxLine = screen.getByText(/Bounding box \[x, y, w, h\]/i);
    expect(bboxLine).toHaveTextContent("Bounding box [x, y, w, h] 0.10, 0.20, 0.30, 0.40");

    const confirmed = screen.getByRole("region", { name: "Confirmed people" });
    expect(within(confirmed).getByText("Alice Tan")).toBeInTheDocument();
    expect(within(confirmed).queryByText("Unnamed face cluster 1")).toBeNull();
  });

  it("confirms a cluster as a new UTF-8 person name and refreshes", async () => {
    const user = userEvent.setup();
    await renderPeople();
    await screen.findByText("Unnamed face cluster 1");

    const clusterCard = screen.getByRole("article", { name: /Unnamed face cluster 1/i });
    await user.click(within(clusterCard).getByRole("button", { name: "Confirm as new person" }));
    const dialog = await screen.findByRole("dialog", { name: /Confirm as new person/i });
    const input = within(dialog).getByLabelText("Person name");
    await user.type(input, "陳美玲");
    mocks.api.confirmCluster.mockResolvedValue({
      cluster: { ...candidate, status: "confirmed", entity_id: "person-3", entity_name: "陳美玲" },
      entity: makeEntity("person-3", "person", "陳美玲"),
      change_event_id: "event-1",
    });

    await user.click(within(dialog).getByRole("button", { name: "Confirm person" }));

    await waitFor(() =>
      expect(mocks.api.confirmCluster).toHaveBeenCalledWith("cluster-1", { new_name: "陳美玲" }),
    );
    expect(mocks.api.listFaceClusters).toHaveBeenCalledTimes(2);
    expect(mocks.api.listEntities).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(await screen.findByText(/Confirmed as/i)).toBeInTheDocument();
  });

  it("assigns to an existing person, ignores, and splits selected face observations", async () => {
    const twoFaces = makeFaceCluster("cluster-1", {
      observations: [
        {
          id: "obs-1",
          item_id: "item-a",
          frame_time_s: 4,
          bbox: [0.1, 0.2, 0.3, 0.4],
          det_score: 0.95,
          model: "fake-face",
        },
        {
          id: "obs-2",
          item_id: "item-b",
          frame_time_s: 12,
          bbox: null,
          det_score: 0.88,
          model: "fake-face",
        },
      ],
      face_count: 2,
      item_count: 2,
    });
    mocks.api.listFaceClusters.mockResolvedValue({ clusters: [twoFaces] });
    mocks.api.assignCluster.mockResolvedValue({});
    mocks.api.ignoreCluster.mockResolvedValue({});
    mocks.api.splitCluster.mockResolvedValue({});

    const user = userEvent.setup();
    await renderPeople();
    await screen.findByText("Unnamed face cluster 1");
    const card = screen.getByRole("article", { name: /Unnamed face cluster 1/i });

    await user.selectOptions(within(card).getByLabelText(/Assign unnamed cluster to existing person/i), "person-1");
    await user.click(within(card).getByRole("button", { name: "Assign to person" }));
    expect(mocks.api.assignCluster).toHaveBeenCalledWith("cluster-1", "person-1");
    expect(await screen.findByText(/Assigned to Alice Tan/i)).toBeInTheDocument();

    await user.click(within(card).getByLabelText("Select face observation obs-2"));
    await user.click(within(card).getByRole("button", { name: "Split selected faces" }));
    expect(mocks.api.splitCluster).toHaveBeenCalledWith("cluster-1", ["obs-2"]);
    expect(await screen.findByText(/Split 1 face observation/i)).toBeInTheDocument();

    await user.click(within(card).getByRole("button", { name: "Ignore cluster" }));
    expect(mocks.api.ignoreCluster).toHaveBeenCalledWith("cluster-1");
    await waitFor(() => expect(mocks.api.listFaceClusters).toHaveBeenCalledTimes(4));
  });

  it("renames and merges confirmed people with UTF-8 names and refresh", async () => {
    const user = userEvent.setup();
    await renderPeople();
    const renameButton = await screen.findByRole("button", { name: "Rename Alice Tan" });

    await user.click(renameButton);
    const renameDialog = await screen.findByRole("dialog", { name: /Rename person/i });
    const nameInput = within(renameDialog).getByLabelText("New name");
    expect(nameInput).toHaveFocus();
    await user.clear(nameInput);
    await user.type(nameInput, "艾麗絲");
    mocks.api.renameEntity.mockResolvedValue({});
    await user.click(within(renameDialog).getByRole("button", { name: "Save name" }));
    expect(mocks.api.renameEntity).toHaveBeenCalledWith("person-1", "艾麗絲");
    await waitFor(() => expect(mocks.api.listEntities).toHaveBeenCalledTimes(2));

    await user.click(screen.getByRole("button", { name: "Merge Alice Tan" }));
    const mergeDialog = await screen.findByRole("dialog", { name: /Merge person/i });
    await user.selectOptions(within(mergeDialog).getByLabelText("Merge into"), "person-2");
    mocks.api.mergeEntities.mockResolvedValue({});
    await user.click(within(mergeDialog).getByRole("button", { name: "Merge people" }));
    expect(mocks.api.mergeEntities).toHaveBeenCalledWith("person-1", "person-2");
    await waitFor(() => expect(mocks.api.listEntities).toHaveBeenCalledTimes(3));
  });

  it("shows errors and preserves typed input when a mapping mutation fails", async () => {
    mocks.api.confirmCluster.mockRejectedValue(
      new ApiError("person entity named 'Alice Tan' already exists", 409, "entity_conflict"),
    );
    const user = userEvent.setup();
    await renderPeople();
    await screen.findByText("Unnamed face cluster 1");
    const card = screen.getByRole("article", { name: /Unnamed face cluster 1/i });

    await user.click(within(card).getByRole("button", { name: "Confirm as new person" }));
    const dialog = await screen.findByRole("dialog", { name: /Confirm as new person/i });
    const input = within(dialog).getByLabelText("Person name");
    await user.type(input, "Alice Tan");
    await user.click(within(dialog).getByRole("button", { name: "Confirm person" }));

    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      "person entity named 'Alice Tan' already exists",
    );
    expect(input).toHaveValue("Alice Tan");
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(mocks.api.listFaceClusters).toHaveBeenCalledTimes(1);
  });

  it("closes dialogs with Escape and returns focus to the opener", async () => {
    const user = userEvent.setup();
    await renderPeople();
    await screen.findByText("Unnamed face cluster 1");
    const opener = screen.getByRole("button", { name: "Confirm as new person" });
    await user.click(opener);
    const dialog = await screen.findByRole("dialog", { name: /Confirm as new person/i });
    expect(within(dialog).getByLabelText("Person name")).toHaveFocus();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(opener).toHaveFocus();
  });

  it("denies controls without edit_library and does not call mapping APIs", async () => {
    await renderPeople("regular_member", {
      capabilities: { ...capabilitiesFor("regular_member"), edit_library: false },
    });

    expect(await screen.findByText(/Access restricted/i)).toBeInTheDocument();
    expect(screen.getByText(/People review requires library edit access/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Confirm/i })).toBeNull();
    expect(mocks.api.listFaceClusters).not.toHaveBeenCalled();
    expect(mocks.api.listEntities).not.toHaveBeenCalled();
  });

  it("ignores aborted stale loads under StrictMode", async () => {
    mocks.apiFetch.mockImplementation(async (path: string) => {
      if (path === "/api/auth/me") return makeMe("maintainer");
      throw new Error(`unexpected request ${path}`);
    });
    mocks.api.listFaceClusters.mockImplementation((_status: string, signal?: AbortSignal) =>
      new Promise((_resolve, reject) => {
        const abort = () =>
          reject(Object.assign(new Error("The operation was aborted."), { name: "AbortError" }));
        if (signal?.aborted) abort();
        else signal?.addEventListener("abort", abort, { once: true });
      }),
    );
    render(
      <StrictMode>
        <AuthProvider>
          <PeoplePage />
        </AuthProvider>
      </StrictMode>,
    );
    await screen.findByRole("heading", { name: "People" });
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
