import { LOCALES, LOCALE_NAMES, getLocale, isLocale, setLocale, t } from "./i18n";

/** The language of every label on the screen. The drawing itself is unchanged. */
export function LanguageSelect() {
  return (
    <select
      className="studio-language"
      data-testid="language"
      aria-label={t("Language")}
      value={getLocale()}
      onChange={(event) => {
        if (isLocale(event.target.value)) setLocale(event.target.value);
      }}
    >
      {LOCALES.map((id) => (
        <option key={id} value={id}>
          {LOCALE_NAMES[id]}
        </option>
      ))}
    </select>
  );
}
