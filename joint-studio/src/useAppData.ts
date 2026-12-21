import {
  inspectAppData,
  looksLikeDiskPath,
  readPersistedAgents,
  writePersistedAgents,
  type AppDataStore,
  type GalleryAgentConfig,
  type HostSession,
} from "@joint-studio/core";
import { useEffect, useState } from "react";
import {
  loadDataDirPointer,
  openAppDataFromPointer,
  openOpfsAppData,
  saveDataDirPointer,
  storageKeyFromPath,
  type DataDirPointer,
} from "./appDataBrowser";
import { rememberCloudFolder, storedCloudFolder } from "./cloudFolder";
import { loadGalleryAgentConfigs } from "./GalleryAgentPanel";

export type AppDataBackend = DataDirPointer["backend"];

export function useAppData(host: HostSession) {
  const [store, setStore] = useState<AppDataStore | null>(null);
  const [needsFolder, setNeedsFolder] = useState(false);
  const [recognized, setRecognized] = useState(false);
  const [hydratedAgents, setHydratedAgents] = useState<GalleryAgentConfig[] | null>(null);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const pointer = loadDataDirPointer();
        let opened: AppDataStore | null = null;
        if (pointer) {
          opened = await openAppDataFromPointer(pointer);
          if (opened && pointer.backend === "opfs" && looksLikeDiskPath(pointer.displayPath)) {
            saveDataDirPointer({
              displayPath: opened.displayPath,
              storageKey: pointer.storageKey,
              backend: "opfs",
            });
          }
        } else if (typeof navigator !== "undefined" && typeof navigator.storage?.getDirectory === "function") {
          opened = await openOpfsAppData("Joint Studio");
          saveDataDirPointer({
            displayPath: opened.displayPath,
            storageKey: storageKeyFromPath(opened.displayPath),
            backend: "opfs",
          });
        }
        if (cancelled || !opened) return;
        await hydrate(opened, host, setStore, setRecognized, setNeedsFolder, setHydratedAgents, false);
      } catch {
        /* browser storage optional — Joint Studio still runs in memory */
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [host]);

  async function chooseStore(next: AppDataStore, backend: AppDataBackend = "opfs") {
    rememberPointer(next, backend);
    const previous = store;
    const live = backend === "fsa";
    const shouldMigrate = live || previous !== null;
    if (shouldMigrate) {
      await host.adoptCloudFolder(next, live ? next.displayPath : host.cloudFolderPath());
      await hydrate(next, host, setStore, setRecognized, setNeedsFolder, setHydratedAgents, true);
      return;
    }
    await hydrate(next, host, setStore, setRecognized, setNeedsFolder, setHydratedAgents, false);
  }

  return {
    store,
    needsFolder,
    recognized,
    hydratedAgents,
    chooseStore,
    setNeedsFolder,
  };
}

function rememberPointer(next: AppDataStore, backend: AppDataBackend): void {
  saveDataDirPointer({
    displayPath: next.displayPath,
    storageKey: storageKeyFromPath(next.displayPath),
    backend,
  });
}

async function hydrate(
  store: AppDataStore,
  host: HostSession,
  setStore: (s: AppDataStore) => void,
  setRecognized: (v: boolean) => void,
  setNeedsFolder: (v: boolean) => void,
  setHydratedAgents: (c: GalleryAgentConfig[]) => void,
  alreadyAttached: boolean,
): Promise<void> {
  const info = await inspectAppData(store);
  if (!alreadyAttached) {
    await host.attachAppData(store);
  }
  setRecognized(info.recognized);
  await syncCloudFolderMemory(host);
  const fromDisk = await readPersistedAgents(store);
  const configs = fromDisk.length > 0 ? fromDisk : loadGalleryAgentConfigs();
  if (fromDisk.length === 0 && configs.length > 0) {
    await writePersistedAgents(store, configs);
  }
  setHydratedAgents(configs);
  setStore(store);
  setNeedsFolder(false);
}

async function syncCloudFolderMemory(host: HostSession): Promise<void> {
  const fromSettings = host.cloudFolderPath();
  if (fromSettings) {
    rememberCloudFolder(fromSettings);
    return;
  }
  const stored = storedCloudFolder();
  if (!stored) return;
  try {
    await host.setCloudFolderPath(stored);
    rememberCloudFolder(stored);
  } catch {
    rememberCloudFolder(null);
  }
}

export async function persistAgents(store: AppDataStore | null, configs: GalleryAgentConfig[]) {
  if (store) await writePersistedAgents(store, configs);
}
