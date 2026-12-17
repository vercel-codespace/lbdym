import type {ReactNode} from 'react';
import clsx from 'clsx';
import Link from '@docusaurus/Link';
import Translate from '@docusaurus/Translate';
import Heading from '@theme/Heading';
import styles from './styles.module.css';

type FeatureItem = {
  title: ReactNode;
  to: string;
  description: ReactNode;
};

const FeatureList: FeatureItem[] = [
  {
    title: (
      <Translate id="homepage.features.foundations.title">
        Classical Foundations
      </Translate>
    ),
    to: '/docs/fundamentals/collaborative-filtering',
    description: (
      <Translate id="homepage.features.foundations.description">
        Understand Collaborative Filtering, Content-Based methods, and Matrix
        Factorization (SVD, ALS, BPR) with clear math and practical trade-offs.
      </Translate>
    ),
  },
  {
    title: (
      <Translate id="homepage.features.deepLearning.title">
        Deep Retrieval & Ranking
      </Translate>
    ),
    to: '/docs/deep-learning/two-tower-retrieval',
    description: (
      <Translate id="homepage.features.deepLearning.description">
        Explore Two-Tower ANN retrieval, feature-crossing CTR models (FM,
        DeepFM, DCN), and sequential attention architectures like DIN and
        SASRec.
      </Translate>
    ),
  },
  {
    title: (
      <Translate id="homepage.features.evaluation.title">
        Evaluation & Production
      </Translate>
    ),
    to: '/docs/evaluation-and-serving/evaluation-metrics',
    description: (
      <Translate id="homepage.features.evaluation.description">
        Measure performance with Recall@K, NDCG, GAUC, and online A/B tests,
        and tackle cold start and listwise diversity re-ranking (MMR, DPP).
      </Translate>
    ),
  },
];

function Feature({title, to, description}: FeatureItem) {
  return (
    <div className={clsx('col col--4')}>
      <div className="padding-horiz--md padding-vert--md">
        <Heading as="h3">
          <Link to={to}>{title}</Link>
        </Heading>
        <p>{description}</p>
      </div>
    </div>
  );
}

export default function HomepageFeatures(): ReactNode {
  return (
    <section className={styles.features}>
      <div className="container">
        <div className="row">
          {FeatureList.map((props, idx) => (
            <Feature key={idx} {...props} />
          ))}
        </div>
      </div>
    </section>
  );
}
