/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#090d16',
        panel: '#101622',
        line: '#202a3a',
        muted: '#8b96a9',
        accent: '#8b7cff',
        mint: '#55d6b0',
      },
    },
  },
  plugins: [],
}
