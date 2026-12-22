import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "../auth/AuthContext";
import { ApiError } from "../lib/api";
import { EntitiesPage } from "./EntitiesPage";
import { capabilitiesFor, makeEntity, makeMe } from "../test/fixtures";

const mocks = vi.hoisted(() => ({
  api: {
    listEntities: vi.fn(),
    createEntity: vi.fn(),
    renameEntity: vi.fn(),
    mergeEntities: vi.fn(),
  },
  apiFetch: vi.fn(),
}));

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

async function renderEntities(
  role: "maintainer" | "regular_member" = "regular_member",
  overrides: Parameters<typeof makeMe>[1] = {},
) {
  mocks.apiFetch.mockImplementation(async (path: string) => {
    if (path === "/api/auth/me") return makeMe(role, overrides);
    throw new Error(`unexpected request ${path}`);
  });
  return render(
    <AuthProvider>
      <EntitiesPage />
    </AuthProvider>,
  );
}

const speakerA = makeEntity("speaker-1", "speaker", "Pastor Bob");
const speakerB = makeEntity("speaker-2", "speaker", "林牧師");
const groupA = makeEntity("group-1", "ministry_group", "Worship Team");

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
  mocks.apiFetch.mockReset();
  mocks.api.listEntities.mockImplementation(async (kind?: string) => {
    if (kind === "speaker") return { entities: [speakerA, speakerB] };
    if (kind === "ministry_group") return { entities: [groupA] };
    return { entities: [] };
  });
});

describe("EntitiesPage", () => {
  it("lists speakers and ministry groups separately without events", async () => {
    await renderEntities();

    expect(await screen.findByRole("heading", { name: "Entities" })).toBeInTheDocument();
    const speakers = await screen.findByRole("region", { name: "Speakers" });
    const groups = screen.getByRole("region", { name: "Ministry groups" });

    expect(within(speakers).getByText("Pastor Bob")).toBeInTheDocument();
    expect(within(speakers).getByText("林牧師")).toBeInTheDocument();
    expect(within(groups).getByText("Worship Team")).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Event/i })).toBeNull();
    expect(screen.queryByRole("option", { name: /Person/i })).toBeNull();
    expect(screen.getByText(/Events remain descriptive tags/i)).toBeInTheDocument();
  });

  it("creates a UTF-8 speaker and refreshes both lists", async () => {
    mocks.api.createEntity.mockResolvedValue({
      entity: makeEntity("speaker-3", "speaker", "陳美玲"),
      change_event_id: "event-1",
    });
    const user = userEvent.setup();
    await renderEntities();
    await screen.findByText("Pastor Bob");

    await user.selectOptions(screen.getByLabelText("Entity type"), "speaker");
    await user.type(screen.getByLabelText("New entity name"), "陳美玲");
    await user.click(screen.getByRole("button", { name: "Create entity" }));

    expect(mocks.api.createEntity).toHaveBeenCalledWith("speaker", "陳美玲");
    await waitFor(() => expect(mocks.api.listEntities).toHaveBeenCalledTimes(4));
    expect(await screen.findByText(/Created speaker 陳美玲/i)).toBeInTheDocument();
  });

  it("creates a ministry group", async () => {
    mocks.api.createEntity.mockResolvedValue({
      entity: makeEntity("group-2", "ministry_group", "敬拜隊"),
      change_event_id: "event-2",
    });
    const user = userEvent.setup();
    await renderEntities();
    await screen.findByText("Worship Team");

    await user.selectOptions(screen.getByLabelText("Entity type"), "ministry_group");
    await user.type(screen.getByLabelText("New entity name"), "敬拜隊");
    await user.click(screen.getByRole("button", { name: "Create entity" }));

    expect(mocks.api.createEntity).toHaveBeenCalledWith("ministry_group", "敬拜隊");
  });

  it("renames and merges existing entities with exact UTF-8 names", async () => {
    mocks.api.renameEntity.mockResolvedValue({});
    mocks.api.mergeEntities.mockResolvedValue({});
    const user = userEvent.setup();
    await renderEntities();
    await screen.findByText("林牧師");

    await user.click(screen.getByRole("button", { name: "Rename 林牧師" }));
    const renameDialog = await screen.findByRole("dialog", { name: /Rename speaker/i });
    const input = within(renameDialog).getByLabelText("New name");
    expect(input).toHaveFocus();
    await user.clear(input);
    await user.type(input, "林志明牧師");
    await user.click(within(renameDialog).getByRole("button", { name: "Save name" }));
    expect(mocks.api.renameEntity).toHaveBeenCalledWith("speaker-2", "林志明牧師");
    await waitFor(() => expect(mocks.api.listEntities).toHaveBeenCalledTimes(4));

    await user.click(screen.getByRole("button", { name: "Merge 林牧師" }));
    const mergeDialog = await screen.findByRole("dialog", { name: /Merge speaker/i });
    await user.selectOptions(within(mergeDialog).getByLabelText("Merge into"), "speaker-1");
    await user.click(within(mergeDialog).getByRole("button", { name: "Merge entities" }));
    expect(mocks.api.mergeEntities).toHaveBeenCalledWith("speaker-2", "speaker-1");
    await waitFor(() => expect(mocks.api.listEntities).toHaveBeenCalledTimes(6));
  });

  it("shows duplicate and merge conflict errors while preserving state", async () => {
    mocks.api.createEntity.mockRejectedValue(
      new ApiError("speaker entity named 'Pastor Bob' already exists", 409, "entity_conflict"),
    );
    mocks.api.mergeEntities.mockRejectedValue(
      new ApiError("source entity is not active", 409, "entity_conflict"),
    );
    const user = userEvent.setup();
    await renderEntities();
    await screen.findByText("Pastor Bob");

    await user.type(screen.getByLabelText("New entity name"), "Pastor Bob");
    await user.click(screen.getByRole("button", { name: "Create entity" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "speaker entity named 'Pastor Bob' already exists",
    );
    expect(screen.getByLabelText("New entity name")).toHaveValue("Pastor Bob");

    await user.click(screen.getByRole("button", { name: "Merge Pastor Bob" }));
    const mergeDialog = await screen.findByRole("dialog", { name: /Merge speaker/i });
    await user.selectOptions(within(mergeDialog).getByLabelText("Merge into"), "speaker-2");
    await user.click(within(mergeDialog).getByRole("button", { name: "Merge entities" }));
    expect(await within(mergeDialog).findByRole("alert")).toHaveTextContent(
      "source entity is not active",
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });

  it("denies controls without edit_library", async () => {
    await renderEntities("regular_member", {
      capabilities: { ...capabilitiesFor("regular_member"), edit_library: false },
    });
    expect(await screen.findByText(/Access restricted/i)).toBeInTheDocument();
    expect(mocks.api.listEntities).not.toHaveBeenCalled();
  });
});
