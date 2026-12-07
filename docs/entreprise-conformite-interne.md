# PaieDyali Entreprises — dossier opérationnel RGPD
Version préparatoire 2026-12. Usage interne.
## Cartographie
PaieDyali est responsable des comptes, facturation, support et sécurité ; sous-traitant des bulletins. Render héberge l'application et PostgreSQL en Oregon, accès externe DB fermé. Stripe traite les paiements et OVH la vitrine et les mails ; aucun bulletin ne leur est transmis par l'application. Les PDF sont traités en mémoire, sans historique durable ; purge des références résiduelles et sessions interrompues à tester.
## Conservation cible
- Jetons valables 1 h ; purge des jetons et compteurs expirés après 7 jours.
- Comptes non confirmés : 30 jours, vérifier absence d'engagement financier.
- Comptes résiliés : 90 jours après fin effective, exceptions légales et litiges, conserver preuves contractuelles nécessaires et unicité de promotion.
- Journaux sécurité : 6 mois, sans contenu de paie, secrets ou jetons ; dispositif effectif à valider.
- Factures et pièces comptables : 10 ans, accès limité.
- Sauvegardes des comptes : durée à définir et restauration à tester. Aucun bulletin à inclure.
- Demandes d'effacement : vérifier identité, périmètre et exceptions ; documenter décision. Ne pas supprimer de comptes payants sans rapprochement Stripe.
## Procédure incident
1. Signalement à contact@paiedyali.fr ; consigner heure de connaissance, responsable du suivi, périmètre et symptômes, sans copier de données de paie.
2. Contenir : isoler accès Entreprises si nécessaire, révoquer secrets compromis, préserver preuves.
3. Qualifier confidentialité, intégrité, disponibilité, catégories, personnes et volumes estimés, conséquences et risques ; identifier le rôle de PaieDyali.
4. Sous-traitant : notifier le client responsable sans délai indu et compléter progressivement. Responsable : notifier CNIL sous 72 h après connaissance si risque pour les personnes ; informer les personnes sans délai indu si risque élevé, sous réserve exceptions RGPD.
5. Consigner toutes les violations, même non notifiées, motifs, chronologie, mesures et preuves. Ne pas transmettre de bulletins ou secrets par e-mail.
6. Corriger, tester le rétablissement, clôturer et documenter retour d'expérience.
Direction PaieDyali : responsable opérationnel proposé ; désignation nominative et suppléant à confirmer.
## Transferts
DPA https://render.com/dpa : vérifier couverture contractuelle du compte, annexes, CCT module 3 le cas échéant, sous-traitants, notifications, mesures complémentaires et accès hors EEE. Ne pas déduire une couverture HR de la certification Non-HR. Documenter analyse de transfert, accès administrateurs et nécessité d'AIPD.
## Conditions avant ouverture
- [x] CGV, confidentialité et accord article 28 rédigés et actualisés.
- [x] Conservation cible et procédure incident documentées.
- [ ] DPA applicable et transferts confirmés.
- [ ] Purges, journaux, sauvegardes et restauration validés.
- [ ] Responsable incident désigné, revue juridique et publication des versions définitives.
- [ ] Ne pas ouvrir aux bulletins réels avant validation.
Sources : https://www.cnil.fr/fr/securite-tracer-les-operations ; https://www.cnil.fr/fr/minimiser-les-donnees-collectees ; https://www.cnil.fr/fr/notifier-une-violation-de-donnees-personnelles

## Revue documentaire Render — 7 décembre 2026
- DPA public : https://render.com/dpa ; section 6.2.3, CCT module 3 lorsque PaieDyali est sous-traitant et Render sous-traitant ultérieur ; section 6.2.2, module 2 lorsque PaieDyali est responsable. La section 6.3.9 prévoit la signature réputée des CCT lors de la conclusion du DPA.
- Registre officiel DPF : https://www.dataprivacyframework.gov/participant/9348 ; certification active Non-HR Data. Ne pas considérer automatiquement les bulletins comme couverts ou exclus sans qualification du transfert.
- Documentation sécurité : https://render.com/docs/certifications-compliance ; SOC 2 Type II et ISO 27001 déclarés ; DPA accessible à tous les workspaces via le centre documentaire.
- Décision : conserver Render et l'architecture sans archivage salarial durable. Les traitements en mémoire en Oregon constituent néanmoins un transfert ; les clauses contractuelles et certifications ne suffisent pas seules à conclure à la conformité.
- Reste à obtenir : DPA effectivement applicable au compte PaieDyali, qualification DPF ou CCT pour les données de paie, annexe des mesures techniques, analyse des risques du transfert et des accès administratifs, notifications des sous-traitants, vérification de la purge et de la durée résiduelle en mémoire. Ne pas ouvrir aux bulletins réels avant validation de ces conditions.
