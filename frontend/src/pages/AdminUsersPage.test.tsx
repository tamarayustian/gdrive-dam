import { StrictMode } from "react";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "../auth/AuthContext";
import { ApiError } from "../lib/api";
import type { AdminUser } from "../lib/types";
import { AdminUsersPage } from "./AdminUsersPage";
import { makeAdminUser, makeMe } from "../test/fixtures";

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

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return { ...actual, api: mocks.api, apiFetch: mocks.apiFetch };
});

async function renderAdmin(role: "maintainer" | "leader" | "regular_member" = "maintainer") {
  mocks.apiFetch.mockImplementation(async (path: string) => {
    if (path === "/api/auth/me") return makeMe(role);
    throw new Error(`unexpected request ${path}`);
  });
  return render(
    <AuthProvider>
      <AdminUsersPage />
    </AuthProvider>,
  );
}

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
  mocks.apiFetch.mockReset();
});

describe("AdminUsersPage", () => {
  it("lists users and adds an approved user", async () => {
    const maintainer = makeAdminUser("u-maint", "maint@example.org", "maintainer", {
      display_name: "Mara Maintainer",
    });
    const member = makeAdminUser("u-member", "member@example.org", "regular_member", {
      display_name: "Rae Regular",
    });
    mocks.api.listUsers.mockResolvedValue([maintainer, member]);
    mocks.api.createUser.mockImplementation(async (payload: { email: string; display_name?: string; role: string }) =>
      makeAdminUser("u-new", payload.email, payload.role as "leader", {
        display_name: payload.display_name ?? null,
      }),
    );

    const user = userEvent.setup();
    await renderAdmin("maintainer");

    expect(await screen.findByText("Rae Regular")).toBeInTheDocument();
    expect(mocks.api.listUsers).toHaveBeenCalled();

    await user.type(screen.getByLabelText("Email"), "new@example.org");
    await user.type(screen.getByLabelText("Display name"), "New Leader");
    await user.selectOptions(screen.getByLabelText("Role"), "leader");
    await user.click(screen.getByRole("button", { name: "Add approved user" }));

    expect(mocks.api.createUser).toHaveBeenCalledWith({
      email: "new@example.org",
      display_name: "New Leader",
      role: "leader",
    });
    expect(await screen.findByText("New Leader")).toBeInTheDocument();
  });

  it("keeps the maintainer option unavailable to leaders", async () => {
    mocks.api.listUsers.mockResolvedValue([
      makeAdminUser("u-leader", "leader@example.org", "leader"),
      makeAdminUser("u-maint", "maint@example.org", "maintainer", {
        display_name: "Mara Maintainer",
      }),
    ]);
    await renderAdmin("leader");
    await screen.findByText("Mara Maintainer");

    const addRole = screen.getByLabelText("Role");
    expect(within(addRole).queryByRole("option", { name: "Maintainer" })).toBeNull();
    expect(within(addRole).getByRole("option", { name: "Leader" })).toBeInTheDocument();

    const maintRow = screen.getByText("Mara Maintainer").closest("tr");
    expect(maintRow).not.toBeNull();
    expect(within(maintRow as HTMLElement).queryByLabelText(/Role for maint@example.org/)).toBeNull();
    expect(
      within(maintRow as HTMLElement).getByText(/Only a maintainer can modify maintainer accounts/i),
    ).toBeInTheDocument();
  });

  it("shows server authorization errors and supports disabling/enabling accounts", async () => {
    const maintainer = makeAdminUser("u-maint", "maint@example.org", "maintainer", {
      display_name: "Mara Maintainer",
    });
    const member = makeAdminUser("u-member", "member@example.org", "regular_member", {
      display_name: "Rae Regular",
    });
    mocks.api.listUsers.mockResolvedValue([maintainer, member]);

    mocks.api.updateUser.mockRejectedValueOnce(
      new ApiError("At least one active maintainer must remain", 409, "last_maintainer"),
    );
    const user = userEvent.setup();
    await renderAdmin("maintainer");
    await screen.findByText("Rae Regular");

    await user.click(screen.getByRole("button", { name: "Disable maint@example.org" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "At least one active maintainer must remain",
    );

    mocks.api.updateUser.mockResolvedValueOnce({ ...member, status: "disabled" });
    await user.click(screen.getByRole("button", { name: "Disable member@example.org" }));
    expect(mocks.api.updateUser).toHaveBeenCalledWith("u-member", { status: "disabled" });
    expect(await screen.findByRole("button", { name: "Enable member@example.org" })).toBeInTheDocument();

    mocks.api.updateUser.mockResolvedValueOnce({ ...member, status: "active" });
    await user.click(screen.getByRole("button", { name: "Enable member@example.org" }));
    expect(mocks.api.updateUser).toHaveBeenLastCalledWith("u-member", { status: "active" });

    mocks.api.updateUser.mockResolvedValueOnce({ ...member, role: "team_member" });
    await user.selectOptions(screen.getByLabelText("Role for member@example.org"), "team_member");
    expect(mocks.api.updateUser).toHaveBeenLastCalledWith("u-member", { role: "team_member" });
  });

  it("surfaces server errors when loading users fails", async () => {
    mocks.api.listUsers.mockRejectedValue(new Error("Admin service is unavailable"));
    await renderAdmin("maintainer");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Admin service is unavailable",
    );
  });

  it("ignores an aborted stale load under StrictMode without a false error", async () => {
    mocks.apiFetch.mockImplementation(async (path: string) => {
      if (path === "/api/auth/me") return makeMe("maintainer");
      throw new Error(`unexpected request ${path}`);
    });
    const member = makeAdminUser("u-member", "member@example.org", "regular_member", {
      display_name: "Rae Regular",
    });
    mocks.api.listUsers
      .mockImplementationOnce((_include: boolean, signal?: AbortSignal) =>
        new Promise((_resolve, reject) => {
          const abort = () =>
            reject(Object.assign(new Error("The operation was aborted."), { name: "AbortError" }));
          if (signal?.aborted) abort();
          else signal?.addEventListener("abort", abort, { once: true });
        }),
      )
      .mockResolvedValueOnce([member]);

    render(
      <StrictMode>
        <AuthProvider>
          <AdminUsersPage />
        </AuthProvider>
      </StrictMode>,
    );

    expect(await screen.findByText("Rae Regular")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.queryByText(/Could not load users/i)).toBeNull();
    expect(mocks.api.listUsers).toHaveBeenCalledTimes(2);
  });

  it("disables all row actions while an update is pending", async () => {
    const maintainer = makeAdminUser("u-maint", "maint@example.org", "maintainer", {
      display_name: "Mara Maintainer",
    });
    const member = makeAdminUser("u-member", "member@example.org", "regular_member", {
      display_name: "Rae Regular",
    });
    mocks.api.listUsers.mockResolvedValue([maintainer, member]);
    let resolveUpdate: (value: AdminUser) => void = () => undefined;
    mocks.api.updateUser.mockImplementationOnce(
      () =>
        new Promise<AdminUser>((resolve) => {
          resolveUpdate = resolve;
        }),
    );

    const user = userEvent.setup();
    await renderAdmin("maintainer");
    await screen.findByText("Rae Regular");

    await user.click(screen.getByRole("button", { name: "Disable member@example.org" }));
    expect(screen.getByLabelText("Role for maint@example.org")).toBeDisabled();
    expect(screen.getByLabelText("Role for member@example.org")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Disable maint@example.org" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Disable member@example.org" })).toBeDisabled();

    resolveUpdate({ ...member, status: "disabled" });
    expect(await screen.findByRole("button", { name: "Enable member@example.org" })).toBeEnabled();
    expect(screen.getByLabelText("Role for maint@example.org")).toBeEnabled();
  });
});
