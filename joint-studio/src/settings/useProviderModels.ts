import { isGalleryAgentPresetId, type HostSession } from "@joint-studio/core";
import { useEffect, useState } from "react";

/** Live model ids for a preset provider. Falls back to the preset default until the list arrives. */
export function useProviderModels(
  host: HostSession,
  kind: string,
  url: string,
  apiKey: string,
  fallbackModel: string,
): {
  models: string[];
  status: "" | "loading" | "error";
  /** kind + endpoint the current `models` belong to. */
  sourceKey: string;
} {
  const endpoint = url.trim();
  const sourceKey = `${kind}\0${endpoint}`;
  const [models, setModels] = useState<string[]>(fallbackModel ? [fallbackModel] : []);
  const [status, setStatus] = useState<"" | "loading" | "error">("");
  const [listedKey, setListedKey] = useState(sourceKey);

  useEffect(() => {
    setListedKey(sourceKey);
    setModels(fallbackModel ? [fallbackModel] : []);
    setStatus("");
  }, [sourceKey, fallbackModel]);

  useEffect(() => {
    if (!isGalleryAgentPresetId(kind)) return;
    const key = apiKey.trim();
    if (!key || !endpoint) {
      setStatus("");
      return;
    }
    let cancel = false;
    const timer = window.setTimeout(() => {
      setStatus("loading");
      host
        .listAgentModels({ kind, url: endpoint, apiKey: key })
        .then((ids) => {
          if (cancel) return;
          setModels(ids.length ? ids : fallbackModel ? [fallbackModel] : []);
          setListedKey(sourceKey);
          setStatus("");
        })
        .catch(() => {
          if (cancel) return;
          setModels(fallbackModel ? [fallbackModel] : []);
          setListedKey(sourceKey);
          setStatus("error");
        });
    }, 400);
    return () => {
      cancel = true;
      window.clearTimeout(timer);
    };
  }, [host, kind, endpoint, apiKey, sourceKey, fallbackModel]);

  return { models, status, sourceKey: listedKey };
}
