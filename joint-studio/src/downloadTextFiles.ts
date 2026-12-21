import { zipFiles } from "@joint-studio/core";
import { downloadBytes } from "./appDataBrowser";

export type TextDownloadFile = { name: string; content: string; type?: string };

export type TextDownloadBundle =
  | { kind: "file"; name: string; bytes: Uint8Array; type: string }
  | { kind: "zip"; name: string; bytes: Uint8Array };

export function bundleTextDownloads(
  files: TextDownloadFile[],
  zipName: string,
): TextDownloadBundle | null {
  if (files.length === 0) return null;
  if (files.length === 1) {
    const file = files[0]!;
    return {
      kind: "file",
      name: file.name,
      bytes: new TextEncoder().encode(file.content),
      type: file.type ?? "application/octet-stream",
    };
  }
  return {
    kind: "zip",
    name: zipName,
    bytes: zipFiles(files.map((file) => ({ path: file.name, text: file.content }))),
  };
}

export type TextDownloadResult = { name: string; savedToDisk: boolean };

export function downloadTextFiles(
  files: TextDownloadFile[],
  zipName: string,
): Promise<TextDownloadResult | null> {
  const bundle = bundleTextDownloads(files, zipName);
  if (!bundle) return Promise.resolve(null);
  if (bundle.kind === "file") downloadBytes(bundle.bytes, bundle.name, bundle.type);
  else downloadBytes(bundle.bytes, bundle.name, "application/octet-stream");
  return Promise.resolve({ name: bundle.name, savedToDisk: false });
}
