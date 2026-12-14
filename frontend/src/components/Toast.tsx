import { AlertCircle, CheckCircle2, Info, AlertTriangle } from "lucide-react";
import type { ToastMessage } from "../types/common";

export function ToastStack({ items }: { items: ToastMessage[] }) {
  if (!items.length) return null;
  return (
    <div className="toast-stack" aria-live="polite">
      {items.map((item) => {
        const Icon =
          item.tone === "success"
            ? CheckCircle2
            : item.tone === "error"
              ? AlertCircle
              : item.tone === "warning"
                ? AlertTriangle
                : Info;
        return (
          <div key={item.id} className={`toast-item ${item.tone}`}>
            <Icon size={15} />
            <span>{item.text}</span>
          </div>
        );
      })}
    </div>
  );
}
