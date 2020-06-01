from flask import Blueprint
from flask import jsonify
from model import JobSchema
from model import Job
from flask import request
import Updat_Load_and_Run
import threading
import os
import datetime


job_schema = JobSchema()
jobs_schema = JobSchema(many=True)
routes_blueprint = Blueprint('routes', __name__,)


# Routes
@routes_blueprint.route('/run_script', methods=['GET'])
def run_script():
    query = request.args.get('query', default='1', type=str)
    print(query)
    generated_time_stamp = request.args.get('generated_time_stamp', default='2', type=str)
    # TODO: Insert the timestamp as 'job_id' in the database with status as 'started'
    print(generated_time_stamp)
    obj = Updat_Load_and_Run.load_and_run(target=Updat_Load_and_Run.load_and_run.run_all_in_one, args=(query, generated_time_stamp))
    obj.start()
    print("Started thread")
    return jsonify(message='Script started for query:' + query, job_id=str(generated_time_stamp)), 200


@routes_blueprint.route('/job_status/<string:job_id>')
def get_all_jobs(job_id: str):
    jobs_list = Job.query.all()
    result = jobs_schema.dump(jobs_list)
    return jsonify(result), 200
