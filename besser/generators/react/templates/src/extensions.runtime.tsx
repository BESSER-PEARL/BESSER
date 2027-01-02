import React from "react";
import { Link, Route } from "react-router-dom";

// Hand-written frontend code goes in src/extensions.tsx, beside this file: the generated app loads what
// that file exports, so no generated page is edited. The file is yours: it is not generated and no
// build overwrites it. Every export is optional.
//
// Type each export with Extensions["..."], so that the type-check reads its shape:
//
//   import type { Extensions } from "./extensions.runtime";
//   import { API_BASE_URL } from "./api/generated/client";
//   export const routes: Extensions["routes"] = [{ path: "/stats", element: <Stats /> }];
//   export const menuLinks: Extensions["menuLinks"] = [{ label: "Stats", to: "/stats" }];
//   export const columns: Extensions["columns"] = { Book: [{ label: "Long", render: (row) => (row.pages > 300 ? "yes" : "no") }] };
//   export const tableLinks: Extensions["tableLinks"] = { Book: [{ label: "Stock report", href: `${API_BASE_URL}/book/report/` }] };
//   export const rowActions: Extensions["rowActions"] = { Book: [{ label: "Archive", onClick: (row) => archive(row.id) }] };
//   export const pageTops: Extensions["pageTops"] = { Books: <Notice /> };
//   export const pageSections: Extensions["pageSections"] = { Books: <Summary /> };
export interface Extensions {
  /** Pages of your own: a route and what it shows. */
  routes?: Array<{ path: string; element: React.ReactNode }>;
  /** Entries added to the menu, after the generated ones: a route of the app or a full URL. */
  menuLinks?: Array<{ label: string; to: string }>;
  /** Columns added to the tables of a class, by class name: a header and what a row shows in it. */
  columns?: Record<string, Array<{ label: string; render: (row: any) => React.ReactNode }>>;
  /** Links shown above the tables of a class, by class name (an export, a report). */
  tableLinks?: Record<string, Array<{ label: string; href: string }>>;
  /** Buttons on every row of the tables of a class, by class name. */
  rowActions?: Record<string, Array<{ label: string; onClick: (row: any) => void }>>;
  /** Content added above the content of a generated page, under its menu, by the page's name. */
  pageTops?: Record<string, React.ReactNode>;
  /** Content added at the end of a generated page, by the page's name (its file in src/pages). */
  pageSections?: Record<string, React.ReactNode>;
}

// The file is optional: a glob matches it when it is there and nothing when it is not, where an import
// of a missing file would stop the build.
const found = import.meta.glob<Record<string, unknown>>("./extensions.tsx", { eager: true });
const exported: Record<string, unknown> = Object.values(found)[0] ?? {};

// An export of the wrong shape (a list where the others are by class, an object for a list) is left out
// and named in the console: it must not take the generated pages down. Typing each export with
// Extensions["..."] makes the type-check catch it before that.
const ignored = (name: string, expected: string): undefined => {
  console.error(`[extensions] src/extensions.tsx: '${name}' is ignored, it must be ${expected}`);
  return undefined;
};
const list = <T,>(name: string): T[] | undefined => {
  const value = exported[name];
  if (value === undefined) return undefined;
  return Array.isArray(value) ? (value as T[]) : ignored(name, "a list");
};
const byName = <T,>(name: string, key: string, lists = true): Record<string, T> | undefined => {
  const value = exported[name];
  if (value === undefined) return undefined;
  const fits = typeof value === "object" && value !== null && !Array.isArray(value) && !React.isValidElement(value)
    && (!lists || Object.values(value).every(Array.isArray));
  return fits ? (value as Record<string, T>) : ignored(name, `an object by ${key}${lists ? ", each a list" : ""}`);
};

export const extensions: Extensions = {
  routes: list("routes"),
  menuLinks: list("menuLinks"),
  columns: byName("columns", "class name"),
  tableLinks: byName("tableLinks", "class name"),
  rowActions: byName("rowActions", "class name"),
  pageTops: byName("pageTops", "page name", false),
  pageSections: byName("pageSections", "page name", false),
};

/** The columns of src/extensions.tsx for the tables of ``entity``: a ``render`` that throws (a missing
 * related object) shows a mark in that cell and leaves the table up. */
export const extraColumnsOf = (entity?: string): NonNullable<Extensions["columns"]>[string] | undefined => {
  const columns = entity ? extensions.columns?.[entity] : undefined;
  return columns?.map((column) => ({
    label: column.label,
    render: (row: any) => {
      try {
        return column.render(row);
      } catch (error) {
        console.error(`[extensions] column '${column.label}' of ${entity} failed:`, error);
        return <span title="Error in src/extensions.tsx">!</span>;
      }
    },
  }));
};
const extraColumnsByEntity: Record<string, ReturnType<typeof extraColumnsOf>> = {};
/** The same list on every call, so a table's memoised columns stay stable. */
export const stableExtraColumns = (entity?: string): ReturnType<typeof extraColumnsOf> => {
  if (!entity) return undefined;
  if (!(entity in extraColumnsByEntity)) extraColumnsByEntity[entity] = extraColumnsOf(entity);
  return extraColumnsByEntity[entity];
};

/** The pages of src/extensions.tsx as routes, for the app's <Routes>. Each has its own boundary: one
 * that fails shows a message in its place, and the next page starts clean. */
export const extensionRoutes = (): React.ReactElement[] => {
  return (extensions.routes ?? []).map((route) => {
    const props = {
      path: route.path,
      element: <ExtensionBoundary key={route.path} what={`the page ${route.path}`}>{route.element}</ExtensionBoundary>,
    };
    return <Route key={route.path} {...props} />;
  });
};

const isUrl = (to: string): boolean => /^[a-z][a-z0-9+.-]*:/i.test(to);

/** The menu entries of src/extensions.tsx, as items of the generated menu's list
    (as plain links in a menu that is no list), with the look of its own links. */
export const MenuExtras: React.FC<{
  itemStyle?: React.CSSProperties;
  linkClassName?: string;
  inList?: boolean;
}> = ({ itemStyle, linkClassName, inList = true }) => (
  <>
    {(extensions.menuLinks ?? []).map((link, index) => {
      const key = `${index}:${link.to}`;
      const entry = isUrl(link.to)
        ? <a key={key} className={linkClassName} href={link.to}>{link.label}</a>
        : <Link key={key} className={linkClassName} to={link.to}>{link.label}</Link>;
      return inList ? <li key={key} style={itemStyle}>{entry}</li> : entry;
    })}
  </>
);

/** What src/extensions.tsx adds at the end of the page ``page``, or with ``top`` above its content. */
export const PageExtras: React.FC<{ page: string; top?: boolean }> = ({ page, top }) => {
  const section = (top ? extensions.pageTops : extensions.pageSections)?.[page];
  return section ? <ExtensionBoundary what={`the ${top ? "top" : "section"} of ${page}`}>{section}</ExtensionBoundary> : null;
};

/** The links src/extensions.tsx shows above the tables of ``entity``. */
export const TableLinks: React.FC<{ entity?: string }> = ({ entity }) => {
  const links = (entity && extensions.tableLinks?.[entity]) || [];
  if (links.length === 0) return null;
  return (
    <div className="table-links" style={{ display: "flex", gap: "12px", margin: "8px 0" }}>
      {links.map((link, index) => (
        <a key={`${index}:${link.href}`} href={link.href}>{link.label}</a>
      ))}
    </div>
  );
};

/** Hand-written content that throws shows a message in its place: the generated page stays up. */
export class ExtensionBoundary extends React.Component<
  { what: string; children: React.ReactNode },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  componentDidCatch(error: unknown): void {
    console.error(`[extensions] ${this.props.what} failed:`, error);
  }

  render(): React.ReactNode {
    if (this.state.failed) {
      return <div role="alert">Error in src/extensions.tsx: {this.props.what}</div>;
    }
    return this.props.children;
  }
}
