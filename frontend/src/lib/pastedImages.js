// Images that arrive with pasted or dropped news text: screenshots and copied images come as files,
// pictures inside a copied web article come as <img> links in the HTML part of the clipboard.

export const MAX_IMAGES = 6;
const MIN_SIDE = 48; // smaller <img> tags in copied pages are icons and tracking pixels, not news photos

let counter = 0;
const nextKey = () => `img${Date.now()}-${counter++}`;

const isCheckable = (type) => type.startsWith("image/") && type !== "image/svg+xml";

function fromFile(file) {
  return { key: nextKey(), name: file.name || "pasted image", file, src: URL.createObjectURL(file) };
}

function dataUrlToFile(dataUrl, index) {
  const [head, body] = dataUrl.split(",", 2);
  const type = head.match(/^data:([^;]+)/)?.[1] || "image/png";
  const bytes = head.includes(";base64") ? atob(body) : decodeURIComponent(body);
  const array = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) array[i] = bytes.charCodeAt(i);
  return new File([array], `pasted image ${index + 1}.${type.split("/")[1] || "png"}`, { type });
}

function fromHtml(html) {
  const doc = new DOMParser().parseFromString(html, "text/html");
  const items = [];
  doc.querySelectorAll("img").forEach((img, i) => {
    const src = img.getAttribute("src") || "";
    const w = Number(img.getAttribute("width")) || 0;
    const h = Number(img.getAttribute("height")) || 0;
    if ((w && w < MIN_SIDE) || (h && h < MIN_SIDE)) return;
    if (/^data:image\//i.test(src)) {
      if (/^data:image\/svg/i.test(src)) return;
      try {
        items.push(fromFile(dataUrlToFile(src, i)));
      } catch {
        // malformed data URL: skip it
      }
    } else if (/^https?:\/\//i.test(src) && !/\.svg(\?|#|$)/i.test(src)) {
      const name = decodeURIComponent(new URL(src).pathname.split("/").pop() || "") || new URL(src).hostname;
      items.push({ key: nextKey(), name, url: src, src });
    }
  });
  return items;
}

// All checkable images in a paste or drop (a ClipboardEvent.clipboardData or DragEvent.dataTransfer).
export function imagesFrom(data) {
  if (!data) return [];
  const files = [...(data.files || [])].filter((f) => isCheckable(f.type));
  // "Copy image" puts the picture both as a file and as an <img> link: the file is enough.
  if (files.length) return files.map(fromFile);
  const html = data.getData?.("text/html");
  return html ? fromHtml(html) : [];
}

// Add new images to the list, skipping repeats of the same link, up to MAX_IMAGES.
export function mergeImages(current, added) {
  const seen = new Set(current.filter((i) => i.url).map((i) => i.url));
  const out = [...current];
  for (const item of added) {
    if (item.url && seen.has(item.url)) continue;
    if (out.length >= MAX_IMAGES) {
      if (item.file) URL.revokeObjectURL(item.src);
      continue;
    }
    if (item.url) seen.add(item.url);
    out.push(item);
  }
  return out;
}

export function releaseImages(items) {
  items.forEach((i) => i.file && URL.revokeObjectURL(i.src));
}
