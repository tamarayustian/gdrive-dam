import { useAuth } from "../auth/AuthContext";

function queryDenialCode(): string | null {
  if (typeof window === "undefined") return null;
  const params = new URLSearchParams(window.location.search);
  const error = params.get("error");
  if (error) return error;
  if (params.get("denied")) return "not_approved";
  return null;
}

export function LoginPage() {
  const auth = useAuth();
  const { status, deniedCode, deniedMessage, error, refresh } = auth;

  const queryCode = queryDenialCode();
  const isAuthDenied = status === "denied";
  const denialCode = isAuthDenied ? deniedCode ?? queryCode : queryCode;
  const denied = isAuthDenied || Boolean(queryCode);
  const disabled = denialCode === "account_disabled" || denialCode === "disabled";

  let denialTitle = "This account isn’t on the approved list";
  let denialCopy =
    "Sign in with an approved Google account. Ask a library maintainer or leader to add your email to the allowlist.";

  if (disabled) {
    denialTitle = "This account has been disabled";
    denialCopy =
      "Your Google account is on the approved list, but access is currently disabled. Ask a library maintainer or leader to re-enable it.";
  } else if (
    denialCode === "identity_mismatch" ||
    denialCode === "identity_conflict"
  ) {
    denialTitle = "This Google account can’t be used here";
    denialCopy =
      "That Google identity does not match the approved account. Ask a library maintainer or leader for help, or try another approved Google account.";
  } else if (denialCode === "forbidden") {
    denialTitle = "Access was not granted";
    denialCopy =
      "Your account does not have permission for that area. Ask a library maintainer or leader if you need access.";
  } else if (
    isAuthDenied &&
    (!denialCode || denialCode.startsWith("http_")) &&
    deniedMessage
  ) {
    denialTitle = "Access was not granted";
    denialCopy = deniedMessage;
  } else if (denialCode && denialCode !== "not_approved") {
    denialCopy =
      "Sign-in could not be completed for this account. Ask a library maintainer or leader to confirm your email is on the allowlist.";
  }

  return (
    <main className="signin-screen" id="main-content">
      <section className="signin-brand" aria-label="About the HMCC Film Library">
        <div className="signin-brand-top">
          <div className="brand on-dark static">
            <span className="brand-mark" aria-hidden="true">
              H
            </span>
            <span className="brand-text">
              <span className="brand-name">HMCC</span>
              <span className="brand-sub">Film Library</span>
            </span>
          </div>
        </div>

        <div className="signin-story">
          <div>
            <p className="signin-eyebrow">Internal media archive</p>
            <p className="signin-headline">The church’s film archive, kept in view.</p>
            <p className="signin-copy">
              Search Sunday gatherings, baptisms, ministry moments and the people in
              them. Originals stay in Google Drive; this library keeps the frames,
              notes and tags close at hand.
            </p>
          </div>
          <div className="signin-prints" aria-hidden="true">
            <div className="print-card pr1">
              <div className="print-card-img print-a" />
              <figcaption>Gathering</figcaption>
            </div>
            <div className="print-card pr2">
              <div className="print-card-img print-b" />
              <figcaption>Baptism</figcaption>
            </div>
            <div className="print-card pr3">
              <div className="print-card-img print-c" />
              <figcaption>Ordinary days</figcaption>
            </div>
          </div>
        </div>

        <div className="signin-brand-foot">
          <span className="rule" aria-hidden="true" />
          <span>Approved church media team access only</span>
        </div>
      </section>

      <section className="signin-panel" aria-label="Sign in">
        <div className="signin-box">
          <p className="signin-kicker">HMCC Film Library</p>
          <h1>Sign in to the film library</h1>

          {denied ? (
            <div className="denied-panel" role="alert">
              <span className="denied-icon" aria-hidden="true">
                <svg width="18" height="18" viewBox="0 0 24 24">
                  <path
                    d="M12 3 3.8 19.2h16.4L12 3Zm0 5.3v5.6m0 2.7v.2"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.9"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </span>
              <div>
                <p className="denied-title">{denialTitle}</p>
                <p>{denialCopy}</p>
              </div>
            </div>
          ) : (
            <p className="signin-intro">
              Use your approved Google account. Access is limited to the church media
              team’s allowlist, managed by a maintainer or leader.
            </p>
          )}

          {error && status === "error" ? (
            <div className="denied-panel" role="alert">
              <span className="denied-icon" aria-hidden="true">
                <svg width="18" height="18" viewBox="0 0 24 24">
                  <path
                    d="M12 3 3.8 19.2h16.4L12 3Zm0 5.3v5.6m0 2.7v.2"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.9"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </span>
              <div>
                <p className="denied-title">We couldn’t check your session</p>
                <p>{error}</p>
              </div>
            </div>
          ) : null}

          {!denied ? (
            <a className="btn-google" href="/auth/google/login">
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path
                  fill="#4285F4"
                  d="M21.6 12.2c0-.7-.1-1.4-.2-2H12v3.9h5.4a4.6 4.6 0 0 1-2 3v2.5h3.2c1.9-1.8 3-4.3 3-7.4Z"
                />
                <path
                  fill="#34A853"
                  d="M12 22c2.7 0 5-.9 6.6-2.4l-3.2-2.5c-.9.6-2 1-3.4 1-2.6 0-4.8-1.8-5.6-4.1H3.1v2.6A10 10 0 0 0 12 22Z"
                />
                <path
                  fill="#FBBC05"
                  d="M6.4 14c-.2-.6-.3-1.3-.3-2s.1-1.4.3-2V7.4H3.1A10 10 0 0 0 2 12c0 1.6.4 3.1 1.1 4.6L6.4 14Z"
                />
                <path
                  fill="#EA4335"
                  d="M12 6c1.5 0 2.8.5 3.8 1.5l2.9-2.9A9.7 9.7 0 0 0 12 2a10 10 0 0 0-8.9 5.4l3.3 2.6C7.2 7.8 9.4 6 12 6Z"
                />
              </svg>
              Sign in with Google
            </a>
          ) : null}

          {denied && !disabled ? (
            <div className="signin-after-denied">
              <p className="field-help">
                Already added to the allowlist? Try signing in again with the right
                Google account.
              </p>
              <a className="btn btn-secondary" href="/auth/google/login">
                Try another Google account
              </a>
            </div>
          ) : null}

          {status === "error" ? (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void refresh()}
            >
              Try again
            </button>
          ) : null}

          <div className="signin-notes">
            <div className="signin-note">
              <span className="note-mark" aria-hidden="true">
                <svg width="16" height="16" viewBox="0 0 24 24">
                  <path
                    d="M12 3 5 6v5c0 4.3 2.8 8.2 7 9.8 4.2-1.6 7-5.5 7-9.8V6l-7-3Zm-1 11.2-2.5-2.5 1.1-1.1 1.4 1.4 3.5-3.5 1.1 1.1-4.6 4.6Z"
                    fill="currentColor"
                  />
                </svg>
              </span>
              <div>
                <strong>Google sign-in only</strong>
                <p>No separate password. Your approved Google email identifies you.</p>
              </div>
            </div>
            <div className="signin-note">
              <span className="note-mark" aria-hidden="true">
                <svg width="16" height="16" viewBox="0 0 24 24">
                  <path
                    d="M4 6.5h6.5v6.5H4V6.5Zm9.5 0H20V13h-6.5V6.5ZM4 15h6.5v4H4v-4Zm9.5 0H20v4h-6.5v-4Z"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.7"
                  />
                </svg>
              </span>
              <div>
                <strong>Need access?</strong>
                <p>
                  Ask a library maintainer or leader to add your email to the approved
                  list. There is no self-signup.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>
    </main>
  );
}
