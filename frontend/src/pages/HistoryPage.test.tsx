import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "../auth/AuthContext";
import { ApiError } from "../lib/api";
import { HistoryPage } from "./HistoryPage";
import { makeHistoryEvent, makeMe } from "../test/fixtures";

const mocks = vi.hoisted(() => ({
  api: {
    getHistory: vi.fn(),
    undoChange: vi.fn(),
  },
  apiFetch: vi.fn(),
}));

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

async function renderHistory(role: "team_member" | "leader" | "maintainer" | "regular_member") {
  mocks.apiFetch.mockImplementation(async (path: string) => {
    if (path === "/api/auth/me") return makeMe(role);
    throw new Error(`unexpected request ${path}`);
  });
  return render(
    <AuthProvider>
      <HistoryPage />
    </AuthProvider>,
  );
}

const tagEvent = makeHistoryEvent("event-tag", {
  payload: {
    targets: ["item-a"],
    added: [{ kind: "event", label: "Baptism" }],
    removed: [],
  },
});

const mappingEvent = makeHistoryEvent("event-map", {
  scope: "master_mapping",
  action_type: "rename_entity",
  action: "rename_entity",
  actor: {
    id: "user-leader",
    display_name: "Lee Leader",
    email: "leader@example.org",
    role: "leader",
  },
  targets: ["person-1"],
  payload: {
    targets: ["person-1"],
    old_name: "Alice",
    name: "Alicia",
    kind: "person",
  },
});

function historyPage(events: ReturnType<typeof makeHistoryEvent>[], overrides: Record<string, unknown> = {}) {
  return {
    events,
    total: events.length,
    page: 1,
    per_page: 48,
    has_more: false,
    ...overrides,
  };
}

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
  mocks.apiFetch.mockReset();
});

describe("HistoryPage", () => {
  it.each(["team_member", "leader", "maintainer"] as const)(
    "shows Undo for %s and hides audience-link edit rows",
    async (role) => {
      const linkLike = makeHistoryEvent("event-link", {
        scope: "audience_links",
        action_type: "update_link",
        action: "update_link",
        payload: { targets: ["link-1"], title: "Secret link edit" },
      });
      mocks.api.getHistory.mockResolvedValue(historyPage([tagEvent, mappingEvent, linkLike]));

      await renderHistory(role);

      expect(await screen.findByRole("heading", { name: "History" })).toBeInTheDocument();
      expect(await screen.findByText(/Tagged items/i)).toBeInTheDocument();
      expect(screen.getByText(/Renamed entity/i)).toBeInTheDocument();
      expect(screen.queryByText(/Secret link edit/i)).toBeNull();
      expect(screen.queryByText(/update_link/i)).toBeNull();
      expect(screen.getAllByText("Tess Team").length).toBeGreaterThan(0);
      expect(screen.getAllByText(/team_member@example.org/).length).toBeGreaterThan(0);
      expect(screen.getAllByRole("button", { name: /^Undo / })).toHaveLength(2);
    },
  );

  it("does not show Undo for regular members even when an event claims can_undo", async () => {
    mocks.api.getHistory.mockResolvedValue(
      historyPage([{ ...tagEvent, can_undo: false }, { ...mappingEvent, can_undo: true }]),
    );
    await renderHistory("regular_member");
    expect(await screen.findByText(/Tagged items/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Undo/i })).toBeNull();
  });

  it("undoes an eligible event and refreshes the list", async () => {
    mocks.api.getHistory
      .mockResolvedValueOnce(historyPage([tagEvent]))
      .mockResolvedValueOnce(
        historyPage([
          { ...tagEvent, undone: true, undoable: false, can_undo: false, undone_by_id: "event-undo" },
          makeHistoryEvent("event-undo", {
            action_type: "undo_apply_tags",
            action: "undo_apply_tags",
            undo_of_id: "event-tag",
            undoable: false,
            can_undo: false,
            payload: { targets: ["item-a"], original_action: "apply_tags" },
          }),
        ]),
      );
    mocks.api.undoChange.mockResolvedValue({
      change_event_id: "event-undo",
      new_event_id: "event-undo",
      compensating_event_id: "event-undo",
      undone_change_event_id: "event-tag",
      undo_of_id: "event-tag",
    });
    const user = userEvent.setup();
    await renderHistory("team_member");

    await screen.findByText(/Tagged items/i);
    await user.click(screen.getByRole("button", { name: /^Undo / }));

    expect(mocks.api.undoChange).toHaveBeenCalledWith("event-tag");
    await waitFor(() => expect(mocks.api.getHistory).toHaveBeenCalledTimes(2));
    expect(await screen.findByText(/Undone/i)).toBeInTheDocument();
    expect(screen.getByText(/Undo of Tagged items/i)).toBeInTheDocument();
  });

  it("explains 409 undo conflict blocking changes and leaves the list unchanged", async () => {
    mocks.api.getHistory.mockResolvedValue(historyPage([tagEvent, mappingEvent]));
    mocks.api.undoChange.mockRejectedValue(
      new ApiError(
        "Cannot undo because later changes depend on the same targets",
        409,
        "undo_conflict",
        {
          code: "undo_conflict",
          message: "Cannot undo because later changes depend on the same targets",
          blocking_change_ids: ["event-map"],
          conflicts: [
            {
              change_id: "event-map",
              scope: "master_mapping",
              action_type: "rename_entity",
              reason: "Later change event-map modifies overlapping targets",
            },
          ],
        },
      ),
    );
    const user = userEvent.setup();
    await renderHistory("team_member");

    await screen.findByText(/Tagged items/i);
    const tagCard = screen.getByRole("article", { name: /Tagged items/i });
    await user.click(within(tagCard).getByRole("button", { name: /^Undo / }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Cannot undo because later changes depend on the same targets");
    expect(alert).toHaveTextContent("event-map");
    expect(alert).toHaveTextContent("Later change event-map modifies overlapping targets");
    expect(screen.getByText(/Renamed entity/i)).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /^Undo / }).length).toBeGreaterThan(0);
    expect(mocks.api.getHistory).toHaveBeenCalledTimes(1);
  });

  it("renders load and undo errors clearly", async () => {
    mocks.api.getHistory.mockRejectedValueOnce(new ApiError("History unavailable", 500, "http_500"));
    const first = await renderHistory("team_member");
    expect(await screen.findByRole("alert")).toHaveTextContent("History unavailable");
    first.unmount();

    mocks.api.getHistory.mockResolvedValue(historyPage([tagEvent]));
    mocks.api.undoChange.mockRejectedValue(new ApiError("You don’t have permission", 403, "forbidden"));
    const user = userEvent.setup();
    await renderHistory("team_member");
    await screen.findByText(/Tagged items/i);
    await user.click(screen.getByRole("button", { name: /^Undo / }));
    expect(await screen.findByRole("alert")).toHaveTextContent("You don’t have permission");
  });
});
