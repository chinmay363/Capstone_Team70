"use client";
import { AuthenticatedPage } from "@/components/authenticated-page";
import { AdminDashboard } from "@/components/admin-dashboard";
export default function AdminPage() { return <AuthenticatedPage adminOnly>{(profile) => <AdminDashboard profile={profile} />}</AuthenticatedPage>; }
