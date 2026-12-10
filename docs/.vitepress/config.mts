import { defineConfig } from 'vitepress'

// https://vitepress.dev/reference/site-config
export default defineConfig({
  base: '/linalu/',
  lang: 'en-US',
  title: 'Linalu',
  description: 'A performance-oriented linear algebra library for Luau.',
  themeConfig: {
    // https://vitepress.dev/reference/default-theme-config
    nav: [
      { text: 'Home', link: '/' },
      { text: 'Getting Started', link: '/getting-started' },
      { text: 'API Reference', link: '/api/' }
    ],

    sidebar: [
      {
        text: 'Guide',
        items: [
          { text: 'Getting Started', link: '/getting-started' }
        ]
      },
      {
        text: 'API Reference',
        items: [
          { text: 'Overview & Types', link: '/api/' },
          { text: 'Constructors', link: '/api/constructors' },
          { text: 'Element Access & Views', link: '/api/views' },
          { text: 'Operations & Operators', link: '/api/operations' },
          { text: 'Decompositions & Solvers', link: '/api/decompositions' },
          { text: 'Properties & Analysis', link: '/api/properties' }
        ]
      }
    ],

    outline: {
      level: [2, 3],
      label: 'On this page'
    },

    search: {
      provider: 'local'
    },

    docFooter: {
      prev: 'Previous',
      next: 'Next'
    }
  }
})

