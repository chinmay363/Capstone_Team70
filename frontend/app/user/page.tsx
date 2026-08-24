"use client";
import { AuthenticatedPage } from "@/components/authenticated-page";
import { QueryWorkspace } from "@/components/query-workspace";

export default function UserPage() { return <AuthenticatedPage>{(profile) => <QueryWorkspace profile={profile} />}</AuthenticatedPage>; }
