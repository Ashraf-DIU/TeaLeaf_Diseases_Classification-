/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: { tea: { 50: "#f3f8f1", 100: "#e1efdc", 200: "#c4dfba", 300: "#98c78a", 400: "#68a857", 500: "#478a38", 600: "#366e2b", 700: "#2d5826", 800: "#274622", 900: "#213b1e" } },
    },
  },
  plugins: [],
};
