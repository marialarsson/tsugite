import { Component, type ErrorInfo, type ReactNode } from "react";
import { t } from "./i18n";

/** Keep Floor / Sketch / Joint on screen when a studio view throws. */
export class StudioErrorBoundary extends Component<
  { children: ReactNode; name: string },
  { error: Error | null }
> {
  constructor(props: { children: ReactNode; name: string }) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`WoodStruct ${this.props.name} view failed.`, error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="house-studio" data-testid="studio-error">
        <p>{t("Sketch could not open this house.")}</p>
        <p className="kitchen-note">{this.state.error.message}</p>
        <button
          type="button"
          data-testid="studio-error-retry"
          onClick={() => this.setState({ error: null })}
        >
          {t("Try again")}
        </button>
      </div>
    );
  }
}
