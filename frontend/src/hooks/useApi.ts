import { useCallback, useEffect, useRef, useState } from "react";

/** Load data when ``key`` changes, with loading and error state. Stale responses are ignored. */
export function useApi<T>(load: () => Promise<T>, key: string = "") {
  const [state, setState] = useState<{ data: T | null; error: Error | null; loading: boolean }>({ data: null, error: null, loading: true });
  const latest = useRef(0);
  const loader = useRef(load);
  loader.current = load;
  const reload = useCallback(() => {
    const id = ++latest.current;
    setState((s) => ({ ...s, loading: true, error: null }));
    loader.current().then(
      (data) => id === latest.current && setState({ data, error: null, loading: false }),
      (error: Error) => id === latest.current && setState({ data: null, error, loading: false }),
    );
  }, []);
  useEffect(() => { reload(); }, [key, reload]);
  return { ...state, reload };
}
