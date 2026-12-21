import { translatePhrase } from "@joint-studio/core";

export { LOCALES, LOCALE_NAMES, getLocale, isLocale, onLocaleChange, setLocale } from "@joint-studio/core";
export type { Locale } from "@joint-studio/core";

const STORAGE_KEY = "woodstruct.locale";

/** The words on the screen, in the language the reader chose. */
export function t(text: string | number | null | undefined, vars?: Record<string, string | number>): string {
  if (text === null || text === undefined || text === "") return "";
  if (typeof text === "number") return String(text);
  return translatePhrase(text, vars);
}

export function rememberLocale(language: string): void {
  if (typeof localStorage === "undefined") return;
  localStorage.setItem(STORAGE_KEY, language);
}

export function storedLocale(): string | null {
  if (typeof localStorage === "undefined") return null;
  return localStorage.getItem(STORAGE_KEY);
}
