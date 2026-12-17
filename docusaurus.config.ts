import {themes as prismThemes} from 'prism-react-renderer';
import type {Config} from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';

// This runs in Node.js - Don't use client-side code here (browser APIs, JSX...)

const config: Config = {
  clientModules: ['./vercel-analytics.js'],
  title: 'RecSys Docs',
  tagline: 'A practical guide to modern recommendation algorithms',
  favicon: 'img/logo.svg',

  // Future flags, see https://docusaurus.io/docs/api/docusaurus-config#future
  future: {
    v4: true, // Improve compatibility with the upcoming Docusaurus v4
  },

  url: 'https://example.com',
  baseUrl: '/',

  onBrokenLinks: 'throw',

  i18n: {
    defaultLocale: 'en',
    locales: ['en', 'zh-Hans', 'ja', 'ko', 'es', 'fr'],
    localeConfigs: {
      en: {
        label: 'English',
        htmlLang: 'en-US',
      },
      'zh-Hans': {
        label: '简体中文',
        htmlLang: 'zh-CN',
      },
      ja: {
        label: '日本語',
        htmlLang: 'ja-JP',
      },
      ko: {
        label: '한국어',
        htmlLang: 'ko-KR',
      },
      es: {
        label: 'Español',
        htmlLang: 'es-ES',
      },
      fr: {
        label: 'Français',
        htmlLang: 'fr-FR',
      },
    },
  },

  presets: [
    [
      'classic',
      {
        docs: {
          sidebarPath: './sidebars.ts',
        },
        blog: false,
        theme: {
          customCss: './src/css/custom.css',
        },
      } satisfies Preset.Options,
    ],
  ],

  themeConfig: {
    colorMode: {
      respectPrefersColorScheme: true,
    },
    navbar: {
      title: 'RecSys Docs',
      logo: {
        alt: 'RecSys Docs Logo',
        src: 'img/logo.svg',
      },
      items: [
        {
          type: 'docSidebar',
          sidebarId: 'docsSidebar',
          position: 'left',
          label: 'Docs',
        },
        {
          type: 'localeDropdown',
          position: 'right',
        },
      ],
    },
    footer: {
      style: 'dark',
      links: [
        {
          title: 'Fundamentals',
          items: [
            {
              label: 'Overview',
              to: '/docs/intro',
            },
            {
              label: 'Request Walkthrough',
              to: '/docs/request-walkthrough',
            },
            {
              label: 'Collaborative Filtering',
              to: '/docs/fundamentals/collaborative-filtering',
            },
            {
              label: 'Content-Based Filtering',
              to: '/docs/fundamentals/content-based',
            },
            {
              label: 'Matrix Factorization',
              to: '/docs/fundamentals/matrix-factorization',
            },
          ],
        },
        {
          title: 'Deep Learning',
          items: [
            {
              label: 'Two-Tower Retrieval',
              to: '/docs/deep-learning/two-tower-retrieval',
            },
            {
              label: 'CTR & Feature-Crossing Ranking',
              to: '/docs/deep-learning/ctr-ranking',
            },
            {
              label: 'Sequential Recommendation',
              to: '/docs/deep-learning/sequential-recommendation',
            },
          ],
        },
        {
          title: 'Evaluation & Production',
          items: [
            {
              label: 'Evaluation Metrics',
              to: '/docs/evaluation-and-serving/evaluation-metrics',
            },
            {
              label: 'Cold Start & Re-ranking',
              to: '/docs/evaluation-and-serving/cold-start-and-reranking',
            },
            {
              label: 'Feature Engineering & Data',
              to: '/docs/evaluation-and-serving/feature-engineering-and-data',
            },
            {
              label: 'Online Serving & ANN',
              to: '/docs/evaluation-and-serving/serving-architecture-and-ann',
            },
            {
              label: 'Biases & Troubleshooting',
              to: '/docs/evaluation-and-serving/debugging-and-biases',
            },
            {
              label: 'Glossary',
              to: '/docs/glossary',
            },
            {
              label: 'References',
              to: '/docs/references',
            },
          ],
        },
        {
          title: 'Practical Tutorials',
          items: [
            {
              label: 'End-to-End Implementation',
              to: '/docs/practical-tutorials/end-to-end-implementation',
            },
            {
              label: 'E-Commerce Recommendation',
              to: '/docs/practical-tutorials/ecommerce-recommendation',
            },
            {
              label: 'Short-Video & Content Feed',
              to: '/docs/practical-tutorials/short-video-feed',
            },
            {
              label: 'News & Social Feeds',
              to: '/docs/practical-tutorials/news-and-social-feed',
            },
            {
              label: 'Hands-On Mini Recommender',
              to: '/docs/practical-tutorials/hands-on-mini-recsys',
            },
          ],
        },
      ],
      copyright: `Copyright © ${new Date().getFullYear()} RecSys Docs.`,
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
