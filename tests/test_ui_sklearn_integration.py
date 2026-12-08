"""Regression tests for UI-to-estimator integration contracts."""

import ast
import unittest
import pandas as pd
from pathlib import Path
from unittest.mock import patch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from mathy.features import SBS, RFE
from mathy.classifications import (VotingModel, StackingModel, LogisticRegression as LogisticModel,
	LeastSquares, Lasso, GradientDescent, Perceptron)
from mathy.outliers import OutlierFactor
from sklearn.neighbors import LocalOutlierFactor
from sklearn.multiclass import OneVsRestClassifier
from mathy.clusters import Birch


class UIIntegrationContracts( unittest.TestCase ):
	"""Verify the estimator contracts exercised by the application controls."""

	def test_feature_selection( self ) -> None:
		"""Verify classification and regression selectors retain two features."""
		X = np.random.default_rng( 42 ).normal( size=( 60, 4 ) )
		y_class = ( X[ :, 0 ] > 0 ).astype( int )
		y_regression = X[ :, 0 ] * 2.0 + X[ :, 1 ]
		selectors = [
			( SBS( classifier=KNeighborsClassifier( ), k_features=2 ), y_class ),
			( SBS( classifier=KNeighborsRegressor( ), k_features=2, scoring=r2_score ), y_regression ),
			( RFE( k_features=2, estimator=DecisionTreeClassifier( random_state=42 ) ), y_class ),
			( RFE( k_features=2, estimator=DecisionTreeRegressor( random_state=42 ) ), y_regression ) ]
		for selector, y in selectors:
			selector.fit( X, y )
			self.assertEqual( selector.transform( X ).shape, ( 60, 2 ) )

	def test_ensembles( self ) -> None:
		"""Verify native logistic estimators are accepted by ensemble wrappers."""
		X = np.random.default_rng( 42 ).normal( size=( 60, 3 ) )
		y = ( X[ :, 0 ] > 0 ).astype( int )
		estimators = [ ( 'logistic', LogisticRegression( max_iter=1000, random_state=42 ) ),
			( 'tree', DecisionTreeClassifier( random_state=42 ) ) ]
		models = [ VotingModel( estimators=estimators, vote='soft' ),
			StackingModel( est=estimators, final=LogisticRegression( max_iter=1000 ) ) ]
		for model in models:
			model.fit( X, y )
			self.assertEqual( len( model.predict( X ) ), len( y ) )

	def test_birch_evaluation( self ) -> None:
		"""Verify evaluation does not fit again in either label mode."""
		X = np.array( [ [ 0.0 ], [ 0.1 ], [ 10.0 ], [ 10.1 ] ] )
		for compute_labels in [ True, False ]:
			model = Birch( n_clusters=2, compute_labels=compute_labels )
			model.fit( X )
			with patch.object( model.model, 'fit', side_effect=AssertionError( 'Unexpected refit' ) ):
				with patch.object( model.model, 'fit_predict', side_effect=AssertionError( 'Unexpected refit' ) ):
					self.assertEqual( int( model.score( X )[ 'Clusters' ].iloc[ 0 ] ), 2 )
					self.assertEqual( len( model.analyze( X )[ 'Labels' ] ), len( X ) )

	def test_ui_reset_keys( self ) -> None:
		"""Verify the standard application source use the initialized least-squares keys."""
		root = Path( __file__ ).resolve( ).parents[ 1 ]
		for path in [ root / 'app.py' ]:
			source = path.read_text( encoding='utf-8' )
			for suffix in [ 'fit_intercept', 'test_size', 'random_state' ]:
				self.assertIn( f"key='classification_least_squares_{suffix}'", source )
				self.assertNotIn( f"key='classification_leastsquares_{suffix}'", source )

	def test_logistic_configuration( self ) -> None:
		"""Verify elastic-net configuration and explicit one-vs-rest fitting."""
		X = np.random.default_rng( 42 ).normal( size=( 90, 4 ) )
		y = np.tile( np.arange( 3 ), 30 )
		model = LogisticModel( penalty='elasticnet', solver='saga', multiclass='ovr',
			l1_ratio=0.35, iters=2000 )
		self.assertIsInstance( model.model, OneVsRestClassifier )
		self.assertEqual( model.model.estimator.l1_ratio, 0.35 )
		model.fit( X, y )
		self.assertEqual( model.weights.shape, ( 3, 4 ) )
		self.assertEqual( model.predict_probability( X ).shape, ( 90, 3 ) )

	def test_lof_native_parity( self ) -> None:
		"""Verify wrapped training-set detection preserves native automatic contamination."""
		X = np.random.default_rng( 42 ).normal( size=( 60, 3 ) )
		expected = LocalOutlierFactor( n_neighbors=10, contamination='auto' ).fit_predict( X )
		model = OutlierFactor( n_neighbors=10, contamination='auto', novelty=False )
		model.fit( X )
		np.testing.assert_array_equal( model.prediction, expected )

	def test_cca_control_contract( self ) -> None:
		"""Verify separate CCA output names and all three application call sites."""
		root = Path( __file__ ).resolve( ).parents[ 1 ]
		for path in [ root / 'app.py' ]:
			source = path.read_text( encoding='utf-8' )
			self.assertIn( "prefix='cca_X'", source )
			self.assertIn( "prefix='cca_y'", source )
			self.assertEqual( source.count( ' = commit_cca_columns( ' ), 3 )

	def test_model_input_guard( self ) -> None:
		"""Verify changed values, generated columns and changed rows require exploratory consent."""
		root = Path( __file__ ).resolve( ).parents[ 1 ]
		df_source = pd.DataFrame( { 'feature': [ 1.0, 2.0, 3.0 ], 'target': [ 0, 1, 0 ] } )
		for path in [ root / 'app.py' ]:
			tree = ast.parse( path.read_text( encoding='utf-8' ) )
			function = next( node for node in tree.body if isinstance( node, ast.FunctionDef )
				and node.name == 'is_unmodified_model_input' )
			from typing import List
			namespace = { 'pd': pd, 'List': List }
			exec( compile( ast.Module( body=[ function ], type_ignores=[ ] ),
				str( path ), 'exec' ), namespace )
			guard = namespace[ 'is_unmodified_model_input' ]
			columns = [ 'feature', 'target' ]
			self.assertTrue( guard( df_source, df_source.copy( ), columns ) )
			self.assertFalse( guard( df_source, df_source.assign( feature=[ 2.0, 3.0, 4.0 ] ), columns ) )
			self.assertFalse( guard( df_source, df_source.iloc[ :2 ], columns ) )
			self.assertFalse( guard( df_source, df_source.iloc[ ::-1 ], columns ) )
			self.assertFalse( guard( df_source, df_source.rename( columns={ 'feature': 'encoded' } ),
				[ 'encoded', 'target' ] ) )

	def test_least_squares_classification( self ) -> None:
		"""Verify genuine least squares and L1 models preserve arbitrary class labels."""
		X = np.repeat( np.eye( 3 ), 12, axis=0 )
		y = np.repeat( np.array( [ 'alpha', 'beta', 'gamma' ] ), 12 )
		for model in (LeastSquares( ), Lasso( alpha=0.001 )):
			with self.subTest( classifier=type( model ).__name__ ):
				self.assertFalse( model.is_fitted )
				model.fit( X, y )
				self.assertTrue( model.is_fitted )
				np.testing.assert_array_equal( model.predict( X ), y )
				np.testing.assert_array_equal( model.labels, np.unique( y ) )
				self.assertEqual( model.decision_function( X ).shape, (36, 3) )
				self.assertFalse( model.supports_probability )
				self.assertTrue( model.supports_decision_function )
				self.assertEqual( model.score( X, y )[ 'Accuracy Score' ].iloc[ 0 ], 1.0 )
				self.assertEqual( model.training_score, 1.0 )
				self.assertEqual( model.testing_score, 1.0 )

	def test_probability_capabilities( self ) -> None:
		"""Verify capability flags depend on configured estimator loss and voting."""
		self.assertFalse( Perceptron( ).supports_probability )
		self.assertFalse( GradientDescent( loss='hinge' ).supports_probability )
		self.assertTrue( GradientDescent( loss='log_loss' ).supports_probability )
		estimators = [ ('logistic', LogisticRegression( )), ('tree', DecisionTreeClassifier( )) ]
		self.assertFalse( VotingModel( estimators=estimators, vote='hard' ).supports_probability )
		self.assertTrue( VotingModel( estimators=estimators, vote='soft' ).supports_probability )

	def test_least_squares_estimation_methods( self ) -> None:
		"""Verify class labels, score shapes, weight alignment and input preservation."""
		X = np.repeat( np.eye( 3 ), 20, axis=0 )
		y = np.repeat( np.array( [ 'a', 'b', 'c' ] ), 20 )
		for method, weighting in ( ('ols', 'none'), ('weighted', 'balanced'),
			('weighted', 'custom'), ('weighted', 'sample'), ('nonnegative', 'none'),
			('iterative', 'none') ):
			with self.subTest( method=method, weighting=weighting ):
				model = LeastSquares( method=method, weighting=weighting, copy_X=False,
					eta=0.01, shuffle=True )
				X_train, X_test, y_train, y_test = model.split_data( X, y, stratify=True )
				original = X_train.copy( )
				weights = np.ones( len( y_train ) ) if weighting in ( 'custom', 'sample' ) else None
				model.fit( X_train, y_train, sample_weight=weights )
				np.testing.assert_array_equal( X_train, original )
				np.testing.assert_array_equal( X_test, X[ model.test_indices ] )
				np.testing.assert_array_equal( y_test, y[ model.test_indices ] )
				np.testing.assert_array_equal( model.labels, np.unique( y ) )
				self.assertEqual( model.decision_function( X_test ).shape, ( len( y_test ), 3 ) )
				self.assertFalse( model.supports_probability )
				if method == 'nonnegative':
					self.assertTrue( np.all( model.weights >= 0 ) )

	def test_classification_partition_positions( self ) -> None:
		"""Verify partition positions preserve duplicate rows and label alignment."""
		X = np.repeat( np.eye( 3 ), 20, axis=0 )
		y = np.repeat( np.arange( 3 ), 20 )
		for model in ( Perceptron( ), Lasso( ), LogisticModel( ), GradientDescent( ) ):
			X_train, X_test, y_train, y_test = model.split_data( X, y )
			np.testing.assert_array_equal( X_train, X[ model.train_indices ] )
			np.testing.assert_array_equal( X_test, X[ model.test_indices ] )
			np.testing.assert_array_equal( y_test, y[ model.test_indices ] )
			self.assertEqual( len( np.intersect1d( model.train_indices, model.test_indices ) ), 0 )

	def test_classification_performance_layout( self ) -> None:
		"""Verify the classification profile replaces the old metric cards and error chart."""
		source = (Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py').read_text( encoding='utf-8' )
		section = source.split( "elif mode == 'Classification Models':", 1 )[ 1 ].split(
			"elif mode == 'Regression Models':", 1 )[ 0 ]
		performance = section.split( "##### Model Performance", 1 )[ 1 ].split(
			"##### Predictions", 1 )[ 0 ]
		self.assertNotIn( 'st.metric(', performance )
		self.assertIn( 'Classification Performance Profile', performance )
		self.assertIn( 'classification_error_observations_table', section )
		self.assertIn( 'classification_error_pairs_table', section )
		ast.parse( source )

	def test_model_workflow_stage_order( self ) -> None:
		"""Verify the visible data lifecycle is ordered consistently across model modes."""
		source = (Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py').read_text( encoding='utf-8' )
		for mode in ( 'Regression Models', 'Clustering Models', 'Time-Series Models' ):
			section = source.split( f"elif mode == '{mode}':", 1 )[ 1 ].split( '\nelif mode ==', 1 )[ 0 ]
			headings = [ 'Data Shaping', 'Working Data', 'Data Preprocessing', 'Processed Data',
				'Feature Engineering & Selection', 'Engineered Data', 'Training Data', 'Model Training' ]
			positions = [ section.index( f"##### {heading}" ) for heading in headings ]
			self.assertEqual( positions, sorted( positions ), mode )
		ast.parse( source )

	def test_clustering_plot_feature_counts( self ) -> None:
		"""Verify cluster visualization accepts one or two selected axes."""
		import plotly.express as px
		import plotly.graph_objects as go
		from typing import List, Optional
		source = (Path( __file__ ).resolve( ).parents[ 1 ] / 'app.py').read_text( encoding='utf-8' )
		tree = ast.parse( source )
		function = next( node for node in tree.body if isinstance( node, ast.FunctionDef )
			and node.name == 'create_cluster_figure' )
		namespace = { 'pd': pd, 'px': px, 'go': go, 'List': List, 'Optional': Optional,
			'throw_if': lambda name, value: None }
		exec( compile( ast.Module( body=[ function ], type_ignores=[ ] ), 'app.py', 'exec' ), namespace )
		df = pd.DataFrame( { 'x': [ 1, 2, 3 ], 'y': [ 4, 5, 6 ], 'Cluster': [ 0, 1, -1 ] } )
		for columns in ( [ 'x' ], [ 'x', 'y' ] ):
			figure = namespace[ 'create_cluster_figure' ]( df, columns, 'Assignments' )
			self.assertTrue( figure.data )
