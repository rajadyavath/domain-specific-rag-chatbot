import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { AuthProvider } from './context/AuthContext'
import { useAuth } from './context/useAuth'
import AuthPage from './pages/AuthPage'
import Dashboard from './pages/Dashboard'
import './App.css'
function AppRoutes() {
  const { user } = useAuth()
  return <Routes><Route path="/login" element={user ? <Navigate to="/" replace /> : <AuthPage key="login" />} /><Route path="/register" element={user ? <Navigate to="/" replace /> : <AuthPage key="register" register />} /><Route path="/" element={user ? <Dashboard /> : <Navigate to="/login" replace />} /><Route path="*" element={<Navigate to="/" replace />} /></Routes>
}
export default function App() { return <BrowserRouter><AuthProvider><AppRoutes /></AuthProvider></BrowserRouter> }
