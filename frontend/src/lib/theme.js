import { useEffect, useState } from "react";

// White by default; "dark" is a true black theme. Saved per browser.
const KEY = "truthlens-theme";

function read() {
  try {
    return localStorage.getItem(KEY) === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
}

function apply(theme) {
  const root = document.documentElement;
  if (theme === "dark") root.setAttribute("data-theme", "dark");
  else root.removeAttribute("data-theme");
}

export function useTheme() {
  const [theme, setTheme] = useState(read);
  useEffect(() => {
    apply(theme);
    try {
      localStorage.setItem(KEY, theme);
    } catch {
      /* private mode: theme still applies for this visit */
    }
  }, [theme]);
  return [theme, setTheme];
}
