/** Languages the app can show. Add an id here, then a column in the phrase book. */
export const LOCALES = ["en", "de", "ru"] as const;

export type Locale = (typeof LOCALES)[number];

/** Native names, so a reader can find their language in any interface. */
export const LOCALE_NAMES: Record<Locale, string> = {
  en: "English",
  de: "Deutsch",
  ru: "Русский",
};

const listeners = new Set<(locale: Locale) => void>();

let locale: Locale = "en";

export function isLocale(value: string): value is Locale {
  return (LOCALES as readonly string[]).includes(value);
}

export function getLocale(): Locale {
  return locale;
}

export function setLocale(next: Locale): Locale {
  if (!isLocale(next)) throw new Error("Choose English, German, or Russian.");
  if (next === locale) return locale;
  locale = next;
  for (const listener of listeners) listener(locale);
  return locale;
}

export function onLocaleChange(listener: (locale: Locale) => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Tests start from English. */
export function resetLocale(): void {
  locale = "en";
  for (const listener of listeners) listener(locale);
}
