/**
 * Dashboard home.
 *
 * The page itself is deliberately thin: `Dashboard` owns the fetch and the three
 * states, so the route is just where it is mounted. Phase 4's onboarding flow
 * will sit alongside it rather than inside it.
 */
import Dashboard from "@/components/Dashboard";

export default function Home() {
  return <Dashboard />;
}
