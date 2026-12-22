import type { FormEvent } from "react";

interface SearchBarProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  loading?: boolean;
  disabled?: boolean;
}

export function SearchBar({ value, onChange, onSubmit, loading = false, disabled = false }: SearchBarProps) {
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (disabled) return;
    onSubmit();
  };

  return (
    <form className="search-form" role="search" onSubmit={handleSubmit}>
      <svg className="icon search-icon" width="20" height="20" viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="10.5" cy="10.5" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.8" />
        <path d="m15.5 15.5 4.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
      <label className="sr-only" htmlFor="library-search">
        Search library
      </label>
      <input
        id="library-search"
        className="search-input"
        type="search"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder="Describe a scene, person, event, or moment…"
        autoComplete="off"
        disabled={disabled}
      />
      <button className="btn btn-amber" type="submit" disabled={disabled || loading}>
        {loading ? "Searching…" : "Search"}
      </button>
    </form>
  );
}
