import type { GalleryAgentTask } from "@joint-studio/core";
import { t } from "./i18n";

export function GalleryAgentTaskList({
  tasks,
  onPause,
  onResume,
  onDelete,
}: {
  tasks: GalleryAgentTask[];
  onPause: (id: string) => void;
  onResume: (id: string) => void;
  onDelete: (id: string) => void;
}) {
  if (tasks.length === 0) return null;
  return (
    <ul className="gallery-agent-tasks">
      {tasks.map((task, i) => {
        const live = task.state === "running" || task.state === "paused";
        return (
          <li key={task.id} className={`gallery-agent-task is-${task.state}`}>
            <p
              className={`gallery-agent-progress${task.slow ? " is-slow" : ""}`}
              data-testid={
                live && i === 0 ? "gallery-agent-progress" : `gallery-agent-task-${i}-status`
              }
            >
              {taskLabel(task)}
            </p>
            <div className="row">
              {task.state === "running" && (
                <button
                  type="button"
                  data-testid={`gallery-agent-task-${i}-pause`}
                  onClick={() => onPause(task.id)}
                >{t("Pause")}</button>
              )}
              {(task.state === "paused" || task.state === "error") && (
                <button
                  type="button"
                  data-testid={`gallery-agent-task-${i}-resume`}
                  onClick={() => onResume(task.id)}
                >{t("Resume")}</button>
              )}
              <button
                type="button"
                data-testid={`gallery-agent-task-${i}-delete`}
                onClick={() => onDelete(task.id)}
              >{t("Delete")}</button>
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function taskLabel(task: GalleryAgentTask): string {
  if (task.state === "paused") return task.message;
  if (task.state === "error") return task.error ?? task.message;
  return task.message;
}
