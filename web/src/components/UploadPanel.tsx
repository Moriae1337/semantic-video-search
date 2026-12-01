import { type ChangeEvent, type DragEvent, useRef, useState } from "react";

import { errorText, type JobStatus, uploadVideo, type VideoStatus } from "../api";
import { megabytes, seconds } from "../format";
import { isActive } from "../useJobs";
import { UploadIcon } from "./Icons";

const ACCEPT = ".mp4,.mov,.mkv,.avi,.webm,.m4v";

const LABEL: Record<JobStatus, string> = {
  queued: "Queued",
  processing: "Cutting",
  indexing: "Indexing",
  done: "Searchable",
  failed: "Failed",
};

interface Props {
  jobs: VideoStatus[];
  /** Puts a just-accepted upload at the top of the list; polling takes over from there. */
  onUploaded: (job: VideoStatus) => void;
}

/**
 * Upload a video and watch it become searchable.
 *
 * The POST returns as soon as the file is on disk; the backend then cuts, embeds and indexes it
 * in a worker thread, and `useJobs` polls until it is done.
 */
export function UploadPanel({ jobs, onUploaded }: Props) {
  const [upload, setUpload] = useState<{ name: string; size: number; progress: number } | null>(
    null,
  );
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  async function send(file: File) {
    setError(null);
    setUpload({ name: file.name, size: file.size, progress: 0 });
    try {
      const job = await uploadVideo(file, (progress) =>
        setUpload((current) => (current ? { ...current, progress } : current)),
      );
      onUploaded(job);
    } catch (problem) {
      setError(errorText(problem));
    } finally {
      setUpload(null);
      if (input.current) input.current.value = "";
    }
  }

  function onPick(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) void send(file);
  }

  function onDrop(event: DragEvent<HTMLElement>) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) void send(file);
  }

  return (
    <section className="upload" aria-label="Add a video">
      <label
        className={`drop${dragging ? " drop--over" : ""}${upload ? " drop--busy" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <input
          ref={input}
          type="file"
          accept={ACCEPT}
          className="drop__input"
          onChange={onPick}
          disabled={upload !== null}
        />
        <span className="drop__icon">
          <UploadIcon size={24} />
        </span>
        {upload ? (
          <>
            <span className="drop__text">
              Uploading {upload.name} · {megabytes(upload.size)}
            </span>
            <span className="progress">
              <i style={{ transform: `scaleX(${upload.progress})` }} />
            </span>
          </>
        ) : (
          <>
            <span className="drop__text">
              Drop a video here, or <u>choose a file</u>
            </span>
            <span className="drop__hint">
              mp4, mov, mkv, avi, webm — it is cut into segments, embedded and indexed, then you
              can search it
            </span>
          </>
        )}
      </label>

      {error ? (
        <p className="upload__error" role="alert">
          {error}
        </p>
      ) : null}

      {jobs.length > 0 ? (
        <ul className="jobs">
          {jobs.map((job) => (
            <li className="job" key={job.video_id}>
              <span className={`badge badge--${job.status}`}>{LABEL[job.status]}</span>
              <span className="job__name" title={job.filename}>
                {job.title ?? job.filename}
              </span>
              <span className="job__note">
                {job.error ?? job.message}
                {job.duration !== null && job.status === "done" ? ` · ${seconds(job.duration)}` : ""}
              </span>
              {isActive(job) ? <span className="progress progress--indeterminate" /> : null}
            </li>
          ))}
        </ul>
      ) : (
        <p className="upload__empty">
          Nothing uploaded in this session. Videos indexed earlier are searchable all the same.
        </p>
      )}
    </section>
  );
}
